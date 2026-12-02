//! Egress proxy for the sandbox (stage 4). The sandbox keeps `--unshare-net`; its only way
//! out is this HTTP CONNECT proxy on a unix socket bound into it. HTTPS (port 443) only, to
//! host names on the allowlist, and only when every resolved address is public (the same
//! check as web_fetch), so loopback, LAN and the tailnet stay unreachable even for allowed
//! names. The connection goes to the address checked here: no DNS rebinding.

use std::net::IpAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UnixListener, UnixStream};

use super::web::is_public_ip;

const HEAD_BYTES: usize = 8192;
const STEP_TIMEOUT: Duration = Duration::from_secs(10);
/// Upper bound on one tunnel; the sandbox run's own timeout normally ends it first.
const TUNNEL_TIMEOUT: Duration = Duration::from_secs(120);

/// `example.com` matches only itself; `*.example.com` matches its subdomains (not itself).
pub(super) fn host_allowed(host: &str, allow: &[String]) -> bool {
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    allow.iter().any(|a| match a.strip_prefix("*.") {
        Some(sfx) => h.strip_suffix(sfx).is_some_and(|p| p.ends_with('.') && p.len() > 1),
        None => h == *a,
    })
}

/// `CONNECT host:port HTTP/1.x` -> (host, port).
fn parse_connect(head: &str) -> Option<(String, u16)> {
    let mut it = head.lines().next()?.split(' ');
    let (method, target, version) = (it.next()?, it.next()?, it.next()?);
    if method != "CONNECT" || !version.starts_with("HTTP/1.") || it.next().is_some() {
        return None;
    }
    let (host, port) = target.rsplit_once(':')?;
    Some((host.to_string(), port.parse().ok()?))
}

/// Why a CONNECT is refused, or the checked address to dial.
async fn decide(head: &str, allow: &[String]) -> Result<std::net::SocketAddr> {
    let (host, port) = parse_connect(head).ok_or_else(|| anyhow!("only CONNECT (https) is supported"))?;
    if port != 443 {
        bail!("port {port} is not allowed (443 only)");
    }
    if host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok() {
        bail!("IP literals are not allowed; use an allowlisted host name");
    }
    if !host_allowed(&host, allow) {
        bail!("{host} is not on the allowlist");
    }
    let addrs: Vec<_> = tokio::time::timeout(STEP_TIMEOUT, tokio::net::lookup_host((host.as_str(), port)))
        .await
        .map_err(|_| anyhow!("resolving {host} timed out"))?
        .with_context(|| format!("resolving {host}"))?
        .collect();
    if addrs.is_empty() || !addrs.iter().all(|a| is_public_ip(a.ip())) {
        bail!("{host} does not resolve to public addresses only");
    }
    Ok(addrs[0])
}

async fn handle(mut c: UnixStream, allow: Arc<Vec<String>>) -> Result<()> {
    let mut head = Vec::new();
    let mut buf = [0u8; 1024];
    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = tokio::time::timeout(STEP_TIMEOUT, c.read(&mut buf)).await??;
        if n == 0 || head.len() + n > HEAD_BYTES {
            bail!("bad request head");
        }
        head.extend_from_slice(&buf[..n]);
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let line = head.lines().next().unwrap_or("").to_string();
    let addr = match decide(&head, &allow).await {
        Ok(a) => a,
        Err(e) => {
            tracing::info!(request = %line, reason = %e, "sandbox egress denied");
            c.write_all(format!("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nX-Kiki-Reason: {e}\r\n\r\n").as_bytes()).await.ok();
            return Ok(());
        }
    };
    let mut up = tokio::time::timeout(STEP_TIMEOUT, TcpStream::connect(addr)).await??;
    tracing::info!(request = %line, %addr, "sandbox egress allowed");
    c.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n").await?;
    tokio::time::timeout(TUNNEL_TIMEOUT, tokio::io::copy_bidirectional(&mut c, &mut up)).await.ok();
    Ok(())
}

/// Listen on `sock` (replacing a stale socket file) and serve until the process exits.
pub(super) fn spawn(sock: &Path, allow: Vec<String>) -> Result<()> {
    let _ = std::fs::remove_file(sock);
    let l = UnixListener::bind(sock).with_context(|| format!("binding {}", sock.display()))?;
    let allow = Arc::new(allow);
    tokio::spawn(async move {
        loop {
            match l.accept().await {
                Ok((c, _)) => {
                    let allow = allow.clone();
                    tokio::spawn(async move {
                        if let Err(e) = handle(c, allow).await {
                            tracing::debug!(error = %e, "sandbox egress connection failed");
                        }
                    });
                }
                Err(e) => {
                    tracing::warn!(error = %e, "sandbox egress accept failed");
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_matching() {
        let allow = vec!["pypi.org".to_string(), "*.githubusercontent.com".to_string()];
        for h in ["pypi.org", "PyPI.org.", "raw.githubusercontent.com"] {
            assert!(host_allowed(h, &allow), "{h}");
        }
        for h in ["evil-pypi.org", "pypi.org.evil.com", "sub.pypi.org", "githubusercontent.com", "xgithubusercontent.com", ".githubusercontent.com"] {
            assert!(!host_allowed(h, &allow), "{h}");
        }
    }

    #[test]
    fn connect_parsing() {
        assert_eq!(parse_connect("CONNECT pypi.org:443 HTTP/1.1\r\nHost: x\r\n\r\n"), Some(("pypi.org".into(), 443)));
        for h in ["GET http://pypi.org/ HTTP/1.1\r\n", "CONNECT pypi.org HTTP/1.1\r\n", "CONNECT pypi.org:443 HTTP/1.1 x\r\n", "CONNECT a:99999 HTTP/1.1\r\n"] {
            assert_eq!(parse_connect(h), None, "{h:?}");
        }
    }

    #[tokio::test]
    async fn refusals_without_network() {
        let allow = vec!["localhost".to_string(), "pypi.org".to_string()];
        for (head, why) in [
            ("GET / HTTP/1.1\r\n\r\n", "only CONNECT"),
            ("CONNECT pypi.org:80 HTTP/1.1\r\n\r\n", "port 80"),
            ("CONNECT 127.0.0.1:443 HTTP/1.1\r\n\r\n", "IP literals"),
            ("CONNECT [::1]:443 HTTP/1.1\r\n\r\n", "IP literals"),
            ("CONNECT example.com:443 HTTP/1.1\r\n\r\n", "not on the allowlist"),
            // Allowed name, private address: still refused (or unresolvable in the Nix build sandbox).
            ("CONNECT localhost:443 HTTP/1.1\r\n\r\n", "public addresses|resolving localhost"),
        ] {
            let e = decide(head, &allow).await.unwrap_err().to_string();
            assert!(why.split('|').any(|w| e.contains(w)), "{head:?}: {e}");
        }
    }
}
