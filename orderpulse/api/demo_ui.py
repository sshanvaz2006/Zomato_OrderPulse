"""Local browser page for clearly labelled fictional demonstrations."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>OrderPulse | Offline Demo</title>
  <style>
    :root { color-scheme: dark; font-family: system-ui, sans-serif; }
    body { margin: 0; background: #0b1020; color: #edf2ff; }
    main { max-width: 980px; margin: auto; padding: 40px 22px; }
    .badge { color: #9dd8ff; font-size: 13px; font-weight: 700;
             letter-spacing: .12em; text-transform: uppercase; }
    h1 { font-size: clamp(36px, 7vw, 64px); margin: 12px 0; }
    .intro { color: #b7c5dd; max-width: 700px; line-height: 1.6; }
    .notice { background: #302915; color: #ffe1a3; border: 1px solid #68542b;
              border-radius: 12px; padding: 16px; margin: 26px 0; line-height: 1.5; }
    .cards { display: grid; grid-template-columns: repeat(auto-fit,minmax(230px,1fr));
             gap: 14px; }
    .card { background: #141e34; border: 1px solid #293a56;
            border-radius: 14px; padding: 20px; }
    h2 { font-size: 18px; margin: 0 0 10px; }
    .card p { color: #afbfda; font-size: 14px; line-height: 1.5; min-height: 65px; }
    button { background: #8ad2ff; color: #0b1020; border: 0; border-radius: 8px;
             padding: 10px 14px; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .6; cursor: wait; }
    .output { margin-top: 22px; background: #101a2c; border: 1px solid #293a56;
              border-radius: 14px; padding: 20px; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; color: #cce8ff;
          min-height: 80px; line-height: 1.5; }
    footer { color: #98a9c5; margin-top: 24px; font-size: 13px; line-height: 1.6; }
    a { color: #9dd8ff; }
  </style>
</head>
<body>
<main>
  <div class="badge">OrderPulse · local development</div>
  <h1>Explore the prototype.</h1>
  <p class="intro">A fictional, offline-first demonstration of delivery-risk
  and support-resolution components. Choose an example to see its actual API response.</p>

  <div class="notice">
    <strong>Fictional examples only.</strong> Do not enter real customer data.
    The real risk and resolution routes are not ready. No real credit or
    support ticket is created by these examples.
  </div>

  <section class="cards">
    <article class="card">
      <h2>1. Service health</h2>
      <p>See the current development status of the API components.</p>
      <button id="health">Check health</button>
    </article>
    <article class="card">
      <h2>2. Fictional model</h2>
      <p>Score fixed fabricated features. Requires the optional local model artifact.</p>
      <button id="risk">Run fictional score</button>
    </article>
    <article class="card">
      <h2>3. Safe fallback</h2>
      <p>See how the unavailable resolution route responds to a fictional request.</p>
      <button id="resolve">Show fallback</button>
    </article>
    <article class="card">
      <h2>4. Fictional investigation</h2>
      <p>Run fixed tool fixtures and see the zero-credit policy fallback.</p>
      <button id="investigation">Run investigation</button>
    </article>
  </section>

  <section class="output" aria-live="polite">
    <h2 id="result-title">Result</h2>
    <p id="summary">Choose an example above to see what happened.</p>
    <details>
      <summary>View technical response</summary>
      <pre id="result">No request has been made yet.</pre>
    </details>
  </section>

  <footer>
    Model scores are preliminary and not approved for real decisions.
    If configured, the fallback may record a simulated event.
    See the project README for setup and limitations.
    <a href="/docs">Open API documentation</a>
  </footer>
</main>
<script>
const output = document.getElementById("result");
const title = document.getElementById("result-title");
const summary = document.getElementById("summary");

async function run(button, label, url, options) {
  button.disabled = true;
  title.textContent = label;
  output.textContent = "Running...";
  summary.textContent = "Running the selected example...";
  try {
    const response = await fetch(url, options);
    const body = await response.json();

    if (url === "/v1/demo/fictional-investigation" && response.ok) {
      summary.textContent =
        "Fictional investigation complete. " +
        String(body.tool_calls_used) + " fixture tools were used. " +
        "Policy is unverified, so the example returned a zero-credit fallback. " +
        "No real credit or support ticket was created.";
    } else {
      summary.textContent =
        "The example returned HTTP " + response.status +
        ". Open the technical response below for details.";
    }

    output.textContent = "HTTP " + response.status + "\\n" +
                         JSON.stringify(body, null, 2);
  } catch (error) {
    summary.textContent = "Could not complete the example.";
    output.textContent = "Request failed. Check that the local API is running.";
  } finally {
    button.disabled = false;
  }
}

const headers = {"Content-Type": "application/json"};

document.getElementById("investigation").onclick = function() {
  run(this, "Fictional investigation", "/v1/demo/fictional-investigation", {
    method: "POST"
  });
};

document.getElementById("health").onclick = function() {
  run(this, "Service health", "/v1/health");
};

document.getElementById("risk").onclick = function() {
  const features = {
    distance_km: 4,
    promised_eta_min: 35,
    order_hour: 19,
    day_of_week: 1,
    kitchen_load_30m: 1,
    zone_order_count_60m: 4,
    restaurant_key: "fictional_restaurant",
    zone_key: "fictional_zone"
  };
  run(this, "Fictional model score", "/v1/demo/risk-from-features", {
    method: "POST",
    headers: headers,
    body: JSON.stringify(features)
  });
};

document.getElementById("resolve").onclick = function() {
  const request = {
    order_id: "ZMT-DEMO-20220329-000001",
    customer_id: "CUS-00000001",
    channel: "demo",
    message: "My fictional order is late. Please help."
  };
  run(this, "Safe resolution fallback", "/v1/agent/resolve", {
    method: "POST",
    headers: headers,
    body: JSON.stringify(request)
  });
};
</script>
</body>
</html>
"""


@router.get("/demo", response_class=HTMLResponse, include_in_schema=False)
async def browser_demo() -> HTMLResponse:
    """Serve a self-contained page with fixed fictional examples."""
    return HTMLResponse(PAGE)
