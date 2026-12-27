use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use cognitive_inspector::web::start_dashboard;

async fn http_req(addr: std::net::SocketAddr, raw: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    stream.write_all(raw.as_bytes()).await.expect("write");
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.expect("read");
    resp
}

#[tokio::test]
async fn web_dashboard_serves_ui_triggers_sleep_and_executes_blake3_approval() {
    let server = start_dashboard("127.0.0.1:0")
        .await
        .expect("start dashboard");
    let addr = server.addr;

    // 1. HTML dashboard UI loads cleanly
    let html = http_req(addr, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(html.contains("200 OK") && html.contains("EventSource('/events')"));

    // 2. Propose $500 transfer -> locked behind BLAKE3 challenge
    let prop = http_req(addr, "POST /api/propose HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(prop.contains("200 OK") && prop.contains("pay-1") && prop.contains("nonce_hex"));

    // 3. Sign & approve via BLAKE3 -> returns ExecutionReceipt
    let appr = http_req(
        addr,
        "POST /api/approve?id=pay-1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .await;
    assert!(
        appr.contains("200 OK") && appr.contains("Executed safely under ApprovalInterlock"),
        "unexpected approve response: {appr}"
    );

    // 4. Trigger live hazard -> CircuitBreaker raises veto_intensity & EmergencyInterrupt
    let haz = http_req(
        addr,
        "POST /api/trigger?kind=hazard HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .await;
    assert!(
        haz.contains("200 OK") && haz.contains("EmergencyInterrupt"),
        "expected EmergencyInterrupt: {haz}"
    );

    // 5. Offline sleep consolidation endpoint runs cleanly
    let sleep = http_req(addr, "POST /api/sleep HTTP/1.1\r\nHost: localhost\r\n\r\n").await;
    assert!(
        sleep.contains("200 OK") && sleep.contains("replayed_slots"),
        "unexpected sleep response: {sleep}"
    );

    server.shutdown();
}
