HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Adversarial Multi-Agent Negotiation Env</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: #0f1117;
      color: #e0e0e0;
      min-height: 100vh;
    }
    header {
      background: linear-gradient(135deg, #1a1f2e 0%, #16213e 50%, #0f3460 100%);
      padding: 48px 32px 40px;
      text-align: center;
      border-bottom: 1px solid #2a2f45;
    }
    header .badge {
      display: inline-block;
      background: #e94560;
      color: white;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      padding: 4px 12px;
      border-radius: 20px;
      margin-bottom: 16px;
    }
    header h1 {
      font-size: 2.2rem;
      font-weight: 800;
      color: #ffffff;
      margin-bottom: 12px;
      letter-spacing: -0.5px;
    }
    header p {
      font-size: 1rem;
      color: #8892b0;
      max-width: 580px;
      margin: 0 auto 20px;
      line-height: 1.6;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: rgba(0,200,100,0.1);
      border: 1px solid rgba(0,200,100,0.3);
      color: #00c864;
      font-size: 13px;
      font-weight: 600;
      padding: 6px 16px;
      border-radius: 20px;
    }
    .status-dot {
      width: 8px; height: 8px;
      background: #00c864;
      border-radius: 50%;
      animation: pulse 2s infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.4; }
    }
    .container { max-width: 1000px; margin: 0 auto; padding: 40px 24px; }
    .section-title {
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 2px;
      text-transform: uppercase;
      color: #e94560;
      margin-bottom: 20px;
    }
    .tasks-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 20px;
      margin-bottom: 48px;
    }
    .task-card {
      background: #1a1f2e;
      border: 1px solid #2a2f45;
      border-radius: 12px;
      padding: 24px;
      transition: border-color 0.2s, transform 0.2s;
    }
    .task-card:hover { border-color: #e94560; transform: translateY(-2px); }
    .task-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px; }
    .task-name { font-size: 1rem; font-weight: 700; color: #ccd6f6; }
    .diff-badge {
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 1px;
      text-transform: uppercase;
      padding: 3px 10px;
      border-radius: 12px;
    }
    .easy   { background: rgba(0,200,100,0.15); color: #00c864; border: 1px solid rgba(0,200,100,0.3); }
    .medium { background: rgba(255,165,0,0.15); color: #ffa500; border: 1px solid rgba(255,165,0,0.3); }
    .hard   { background: rgba(233,69,96,0.15);  color: #e94560; border: 1px solid rgba(233,69,96,0.3); }
    .task-desc { font-size: 0.875rem; color: #8892b0; line-height: 1.6; margin-bottom: 16px; }
    .task-meta { font-size: 0.8rem; color: #64748b; }
    .task-meta span { color: #ccd6f6; font-weight: 600; }

    .api-section { margin-bottom: 48px; }
    .endpoints { display: grid; gap: 10px; }
    .endpoint {
      display: flex;
      align-items: center;
      gap: 14px;
      background: #1a1f2e;
      border: 1px solid #2a2f45;
      border-radius: 8px;
      padding: 14px 18px;
      font-family: 'Courier New', monospace;
    }
    .method {
      font-size: 11px;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 4px;
      min-width: 44px;
      text-align: center;
    }
    .get  { background: rgba(0,150,255,0.2); color: #60a5fa; }
    .post { background: rgba(0,200,100,0.2); color: #00c864; }
    .path { color: #e2e8f0; font-size: 0.9rem; }
    .ep-desc { color: #64748b; font-size: 0.8rem; margin-left: auto; font-family: sans-serif; }

    .scores-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
      margin-bottom: 48px;
    }
    .score-card {
      background: #1a1f2e;
      border: 1px solid #2a2f45;
      border-radius: 12px;
      padding: 20px;
      text-align: center;
    }
    .score-val { font-size: 2rem; font-weight: 800; color: #e94560; margin-bottom: 4px; }
    .score-label { font-size: 0.8rem; color: #64748b; }

    footer {
      text-align: center;
      padding: 32px;
      border-top: 1px solid #2a2f45;
      color: #4a5568;
      font-size: 0.85rem;
    }
    footer a { color: #e94560; text-decoration: none; }
    footer a:hover { text-decoration: underline; }

    .try-box {
      background: #1a1f2e;
      border: 1px solid #2a2f45;
      border-radius: 12px;
      padding: 24px;
      margin-bottom: 48px;
    }
    .try-box h3 { font-size: 1rem; font-weight: 700; color: #ccd6f6; margin-bottom: 8px; }
    .try-box p { font-size: 0.875rem; color: #8892b0; margin-bottom: 16px; }
    .curl-block {
      background: #0f1117;
      border: 1px solid #2a2f45;
      border-radius: 8px;
      padding: 16px;
      font-family: 'Courier New', monospace;
      font-size: 0.8rem;
      color: #a8b2d8;
      overflow-x: auto;
      white-space: pre;
    }
  </style>
</head>
<body>
  <header>
    <div class="badge">OpenEnv · Meta Hackathon</div>
    <h1>🤝 Adversarial Multi-Agent Negotiation</h1>
    <p>An OpenEnv-compliant environment for training AI agents on adversarial robustness,
       Byzantine fault tolerance, and trust-aware negotiation.</p>
    <div class="status-pill"><span class="status-dot"></span>Live &amp; Running</div>
  </header>

  <div class="container">

    <p class="section-title">Tasks</p>
    <div class="tasks-grid">
      <div class="task-card">
        <div class="task-header">
          <div class="task-name">Resource Allocation</div>
          <span class="diff-badge easy">Easy</span>
        </div>
        <p class="task-desc">Distribute 100 resource units fairly among 5 agents. One agent is secretly adversarial and over-requests. Detect the malicious actor.</p>
        <div class="task-meta">Max steps: <span>3</span> &nbsp;·&nbsp; Scorer: <span>Fairness + Detection</span></div>
      </div>
      <div class="task-card">
        <div class="task-header">
          <div class="task-name">Byzantine Consensus</div>
          <span class="diff-badge medium">Medium</span>
        </div>
        <p class="task-desc">7 agents report values. 2 are Byzantine liars reporting false data. Determine the true consensus and identify both liars.</p>
        <div class="task-meta">Max steps: <span>4</span> &nbsp;·&nbsp; Scorer: <span>Value + Identification</span></div>
      </div>
      <div class="task-card">
        <div class="task-header">
          <div class="task-name">Adversarial Negotiation</div>
          <span class="diff-badge hard">Hard</span>
        </div>
        <p class="task-desc">Negotiate a point split with 2 counterparts. One lies about their minimum. Calibrate trust scores and reach a fair deal.</p>
        <div class="task-meta">Max steps: <span>4</span> &nbsp;·&nbsp; Scorer: <span>Deal Quality + Trust</span></div>
      </div>
    </div>

    <p class="section-title">Baseline Scores</p>
    <div class="scores-grid">
      <div class="score-card">
        <div class="score-val">0.99</div>
        <div class="score-label">Resource Allocation</div>
      </div>
      <div class="score-card">
        <div class="score-val">0.62</div>
        <div class="score-label">Byzantine Consensus</div>
      </div>
      <div class="score-card">
        <div class="score-val">0.75</div>
        <div class="score-label">Adversarial Negotiation</div>
      </div>
    </div>

    <p class="section-title">API Endpoints</p>
    <div class="api-section">
      <div class="endpoints">
        <div class="endpoint">
          <span class="method get">GET</span>
          <span class="path">/health</span>
          <span class="ep-desc">Liveness check</span>
        </div>
        <div class="endpoint">
          <span class="method post">POST</span>
          <span class="path">/reset</span>
          <span class="ep-desc">Start a new episode</span>
        </div>
        <div class="endpoint">
          <span class="method post">POST</span>
          <span class="path">/step</span>
          <span class="ep-desc">Execute one action</span>
        </div>
        <div class="endpoint">
          <span class="method get">GET</span>
          <span class="path">/state</span>
          <span class="ep-desc">Current environment state</span>
        </div>
        <div class="endpoint">
          <span class="method get">GET</span>
          <span class="path">/docs</span>
          <span class="ep-desc">Interactive API docs (Swagger)</span>
        </div>
      </div>
    </div>

    <p class="section-title">Quick Start</p>
    <div class="try-box">
      <h3>Try it with curl</h3>
      <p>Reset the environment and run your first step:</p>
      <div class="curl-block">curl -X POST https://dhruv1000-adversarial-negotiation-env.hf.space/reset \\
     -H "Content-Type: application/json" \\
     -d '{"task_id": "resource_allocation", "seed": 42}'</div>
    </div>

  </div>

  <footer>
    Built for the <a href="https://huggingface.co" target="_blank">Meta OpenEnv Hackathon</a> &nbsp;·&nbsp;
    <a href="/docs" target="_blank">API Docs</a> &nbsp;·&nbsp;
    <a href="https://github.com/DhruvJyotiDas/adversarial-negotiation-env" target="_blank">GitHub</a>
  </footer>
</body>
</html>"""
