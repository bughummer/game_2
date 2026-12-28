// ML Assistant chat panel (ml-assistant design C19). Loaded after app.js and reuses its globals
// (api, el, toast, title, view). It holds no agent logic: it calls /api/agent/... and renders
// the SessionView. Every string from the model, a tool, a file or a column goes into the page as
// a text node (el() children or textContent). Nothing here assigns HTML markup.

"use strict";

(() => {
  const TERMINAL = new Set(["completed", "cancelled", "failed"]);
  const STATUS_TEXT = {
    running: "Running",
    waiting_for_approval: "Waiting for your approval",
    waiting_for_job: "Waiting for jobs",
    waiting_for_user: "Waiting for you",
    completed: "Completed",
    failed: "Failed",
    cancelled: "Cancelled",
  };
  const REVIEW_LABELS = {
    file_name: "File name",
    size_bytes: "Size (bytes)",
    destination_prefix: "Destination",
    content_hash: "Content hash",
    draft_id: "Draft",
    revision: "Revision",
    assumptions: "Assumptions",
    file_id: "File id",
    critic_model_id: "Critic model",
    reviewer_model_id: "Reviewer model",
    same_model: "Same model family as an author",
  };
  // A message sent in these states is a steer: stored now, read by the agent at its next step.
  const STEERABLE = new Set(["running", "waiting_for_approval", "waiting_for_job"]);
  // Committed entries that replace the live (draft) preview of the model call that wrote them.
  const LIVE_REPLACED_BY = new Set(["assistant_text", "tool_call", "error", "final_answer"]);
  const MAX_BATCH = 10;
  const MAX_FILES = 100;

  // One open panel at a time. `sid` is null on the session list.
  const S = {
    config: null,
    root: null,
    sid: null,
    timer: null,
    view: null,
    lastSeq: 0,
    seen: new Set(),
    entries: [],
    resumed: false,
    cards: new Map(),
    keys: {},
    files: new Map(), // `${name}\0${sha256}` -> File picked in this page
    uploads: new Set(), // action ids started (or failed and parked until "Retry")
    missing: null, // { action_id, key, name } when the page no longer holds the file
    uploadNote: "",
    failedAction: null,
    N: null,
    railBtn: null,
    es: null, // EventSource of the open session, or null when polling only
    liveAt: 0, // when the stream last delivered a message
    soon: null, // debounce timer for "a commit happened, read it now"
    steerChips: new Map(), // steer entry seq -> state label node
    sendBtn: null,
    lane: null, // the member whose transcript is shown (a session id); null is the lead
    laneSeq: 0,
    laneSeen: new Set(),
    drafts: new Map(), // lane key ("lead" or a member id) -> draft preview state
    draftChips: new Map(), // lane key -> the one-line draft hint on that lane's card
  };

  // --- helpers ---------------------------------------------------------------------------
  const json = (v) => JSON.stringify(v, null, 2);
  const money = (x) => (typeof x === "number" ? `$${x.toFixed(2)}` : "—");
  const pre = (v) => el("pre", { class: "as-pre" }, typeof v === "string" ? v : json(v));
  const badge = (text, cls) => el("span", { class: `badge${cls ? ` ${cls}` : ""}` }, text);
  const label = (text) => el("div", { class: "as-label" }, text);
  const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  const isScalar = (v) => v === null || ["string", "number", "boolean"].includes(typeof v);
  const cell = (v) => (isScalar(v) ? (v === null ? "—" : String(v)) : JSON.stringify(v));
  const short = (v, n = 500) => {
    const t = typeof v === "string" ? v : JSON.stringify(v);
    return t.length > n ? `${t.slice(0, n - 3)}...` : t;
  };
  const fileKey = (name, sha) => `${name}\0${String(sha).toLowerCase()}`;
  const alive = () => Boolean(S.root && S.root.isConnected && S.sid);
  // A team is finished only when the lead and every member are; a plain session when it is.
  const teamDone = (v) => Boolean(v) && TERMINAL.has(v.status) && (!v.team || v.team.finished);
  const DOT = { running: "run", waiting_for_approval: "wait", waiting_for_job: "wait", waiting_for_user: "wait", completed: "ok", failed: "fail", cancelled: "fail" };

  async function attempt(fn) {
    try {
      return await fn();
    } catch (err) {
      toast(err.message, true);
      return undefined;
    }
  }

  // --- rail entry ------------------------------------------------------------------------
  function mountRail() {
    const steps = document.getElementById("steps");
    if (!steps || document.getElementById("as-rail")) return;
    S.railBtn = el(
      "button",
      { class: "step", "aria-current": "false", onclick: () => openPanel() },
      el("span", { class: "num" }, "AI"),
      el("span", {}, "Assistant")
    );
    steps.after(el("div", { class: "as-rail", id: "as-rail" }, S.railBtn));
    // app.js re-renders its own steps; once its view replaces ours, drop our highlight.
    steps.addEventListener("click", () =>
      setTimeout(() => {
        if (!S.root || !S.root.isConnected) {
          stopPolling();
          S.railBtn.setAttribute("aria-current", "false");
        }
      }, 0)
    );
  }

  async function openPanel() {
    stopPolling();
    S.railBtn.setAttribute("aria-current", "true");
    document.querySelectorAll("#steps .step").forEach((b) => b.setAttribute("aria-current", "false"));
    title("Assistant", "Describe a goal. Steps that change or cost something wait for your approval.");
    S.sid = null;
    S.root = el("div", { class: "as" }, el("div", { class: "panel" }, el("p", { class: "empty" }, "Loading…")));
    view().replaceChildren(S.root);
    S.config = await attempt(() => api.get("/agent/config"));
    if (!S.config) {
      S.root.replaceChildren(
        el("div", { class: "panel" }, el("p", { class: "empty" }, "The assistant is not available on this deployment."))
      );
      return;
    }
    renderSessions();
  }

  // --- session list ----------------------------------------------------------------------
  async function renderSessions() {
    stopPolling();
    S.sid = null;
    const goal = el("textarea", { rows: "3", placeholder: "Train a churn model on my CSV and tell me which model is best." });
    const list = el("div", {}, el("p", { class: "empty" }, "Loading sessions…"));
    S.root.replaceChildren(
      el(
        "div",
        { class: "panel" },
        el("h3", {}, "New session"),
        el("label", { class: "field" }, el("span", {}, "Goal"), goal),
        el(
          "button",
          {
            class: "primary",
            onclick: () =>
              attempt(async () => {
                const v = await api.post("/agent/sessions", { goal: goal.value, mode: "supervised" });
                openSession(v.session_id, v);
              }),
          },
          "Start session"
        ),
        el("p", { class: "hint", style: "margin-top:10px" }, "Sessions start in Supervised mode.")
      ),
      el("div", { class: "panel" }, el("h3", {}, "Your sessions"), list)
    );
    const page = await attempt(() => api.get("/agent/sessions?limit=50"));
    if (!page) return;
    if (!page.items.length) {
      list.replaceChildren(el("p", { class: "empty" }, "No sessions yet."));
      return;
    }
    const rows = page.items.map((s) =>
      el(
        "tr",
        {},
        el("td", { class: "id" }, s.session_id),
        el("td", {}, statusBadge(s.status)),
        el("td", {}, s.mode),
        el("td", { class: "id" }, s.last_activity_at),
        el("td", {}, el("button", { class: "ghost", onclick: () => openSession(s.session_id) }, "Open"))
      )
    );
    list.replaceChildren(
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, el("th", {}, "Session"), el("th", {}, "Status"), el("th", {}, "Mode"), el("th", {}, "Last activity"), el("th", {}, ""))),
        el("tbody", {}, ...rows)
      )
    );
  }

  function statusBadge(status) {
    const cls = status === "completed" ? "ok" : status === "failed" || status === "cancelled" ? "fail" : "run";
    return badge(STATUS_TEXT[status] || status, cls);
  }

  // --- session panel ---------------------------------------------------------------------
  function openSession(sid, initial) {
    stopPolling();
    closeStream();
    Object.assign(S, {
      steerChips: new Map(),
      sid,
      view: null,
      lastSeq: 0,
      seen: new Set(),
      entries: [],
      resumed: false,
      cards: new Map(),
      keys: {},
      uploads: new Set(),
      missing: null,
      uploadNote: "",
      failedAction: null,
      lane: null,
      laneSeq: 0,
      laneSeen: new Set(),
      drafts: new Map(),
      draftChips: new Map(),
    });
    buildLayout();
    if (initial) {
      apply(initial);
      schedule();
    } else {
      poll();
    }
    openStream();
  }

  function buildLayout() {
    const N = {
      head: el("div", {}),
      cancel: cancelControls(),
      mode: el("div", { class: "panel" }),
      limit: el("div", { class: "panel as-attention", hidden: "true" }),
      approvals: el("div", { class: "panel as-attention", hidden: "true" }),
      transcript: el("div", { class: "as-transcript", "aria-live": "polite" }),
      laneTranscript: el("div", { class: "as-transcript", "aria-live": "polite", hidden: "true" }),
      laneNote: el("p", { class: "hint", hidden: "true" }),
      wake: el("div", { class: "panel as-attention", hidden: "true" }),
      lanes: el("div", { class: "panel", hidden: "true" }),
      review: el("div", { class: "panel", hidden: "true" }),
      critic: el("div", { class: "panel", hidden: "true" }),
      planCritic: el("div", { class: "panel", hidden: "true" }),
      answer: el("div", { class: "panel", hidden: "true" }),
      files: el("div", {}),
      audit: el("div", {}),
    };
    S.N = N;
    const text = el("textarea", { rows: "3", placeholder: "Message the assistant…" });
    const send = () =>
      attempt(async () => {
        if (!text.value.trim()) return;
        const v = await api.post(`/agent/sessions/${S.sid}/messages`, { text: text.value });
        text.value = "";
        apply(v);
        restart();
      });
    text.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send();
    });
    S.root.replaceChildren(
      el("div", { class: "row as-back" }, el("button", { class: "ghost", onclick: () => renderSessions() }, "← All sessions")),
      el("div", { class: "panel" }, N.head, N.cancel),
      N.wake,
      N.lanes,
      N.mode,
      N.limit,
      N.approvals,
      N.review,
      N.critic,
      N.planCritic,
      el(
        "div",
        { class: "panel" },
        el("h3", {}, "Transcript"),
        N.laneNote,
        N.transcript,
        N.laneTranscript,
        el("div", { class: "as-composer" }, text, el("div", { class: "row" }, el("span", { class: "hint" }, "Ctrl+Enter to send"), el("div", { class: "spacer" }), (S.sendBtn = el("button", { class: "primary", onclick: send }, "Send"))))
      ),
      N.answer,
      el("div", { class: "panel" }, el("h3", {}, "Local files"), filePicker(), N.files),
      el(
        "div",
        { class: "panel" },
        el("h3", {}, "Audit trail"),
        el("button", { class: "ghost", onclick: () => loadAudit() }, "Load audit trail"),
        N.audit
      )
    );
  }

  // --- polling ---------------------------------------------------------------------------
  function stopPolling() {
    clearTimeout(S.timer);
    S.timer = null;
  }

  function schedule() {
    if (!alive() || S.timer) return;
    if (teamDone(S.view)) return; // nothing changes without a user action
    let secs = Number(S.config && S.config.web_poll_seconds) > 0 ? Number(S.config.web_poll_seconds) : 1;
    // While the stream delivers, the poll is only a safety net; silence brings the normal pace back.
    if (S.es && Date.now() - S.liveAt < 20000) secs = Math.max(secs, 5);
    S.timer = setTimeout(poll, secs * 1000);
  }

  function restart() {
    stopPolling();
    schedule();
  }

  async function poll() {
    S.timer = null;
    if (!alive()) return;
    const sid = S.sid;
    try {
      const v = await api.get(`/agent/sessions/${sid}?after_seq=${S.lastSeq}`);
      if (sid !== S.sid || !alive()) return;
      apply(v);
      if (S.lane) await pollLane(sid, S.lane);
    } catch (err) {
      toast(err.message, true);
    }
    schedule();
  }

  // The selected member's transcript, read through the lead (the server checks lead and owner).
  async function pollLane(sid, lane) {
    const v = await api.get(`/agent/sessions/${sid}?agent=${encodeURIComponent(lane)}&after_seq=${S.laneSeq}`);
    if (sid !== S.sid || lane !== S.lane || !alive()) return;
    const box = S.N.laneTranscript;
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    for (const e of v.transcript || []) {
      if (S.laneSeen.has(e.seq)) continue;
      S.laneSeen.add(e.seq);
      if (LIVE_REPLACED_BY.has(e.kind)) clearLive(lane);
      appendEntry(box, entryNode(e), lane);
    }
    S.laneSeq = Math.max(S.laneSeq, v.last_seq || 0);
    if (atBottom) box.scrollTop = box.scrollHeight;
  }

  function selectLane(id) {
    if ((id || null) === S.lane) return;
    const old = S.lane;
    S.lane = id || null;
    S.laneSeq = 0;
    S.laneSeen = new Set();
    S.N.laneTranscript.replaceChildren();
    if (old) clearLive(old); // the node was in the box that was just emptied
    S.N.transcript.hidden = Boolean(S.lane);
    S.N.laneTranscript.hidden = !S.lane;
    if (S.view) renderTeam(S.view);
    paintDraft(S.lane || "lead");
    stopPolling();
    poll();
  }

  // --- live stream (SSE) ----------------------------------------------------------------
  // The stream only previews. Its text is a draft: the committed entry (read by the poll)
  // replaces it, and numbers shown as final come from that entry, never from the draft.
  function closeStream() {
    if (S.es) S.es.close();
    S.es = null;
    clearTimeout(S.soon);
    S.soon = null;
    for (const key of [...S.drafts.keys()]) clearLive(key);
  }

  function openStream() {
    if (!alive() || !S.config || !S.config.stream || typeof EventSource === "undefined") return;
    if (teamDone(S.view)) return;
    const sid = S.sid;
    const path = `/agent/sessions/${sid}/events?after_live=0`;
    const es = new EventSource(`/api${path}`);
    S.es = es;
    es.onmessage = (m) => {
      if (sid !== S.sid || !alive()) {
        es.close();
        return;
      }
      S.liveAt = Date.now();
      let ev = null;
      try {
        ev = JSON.parse(m.data);
      } catch (err) {
        return;
      }
      onLive(ev);
    };
    // The browser reconnects by itself; meanwhile the poll runs at its normal pace.
    // A 204 (nothing to stream) or a refusal closes it for good: no reconnect loop, the poll goes on.
    es.onerror = () => {
      if (sid !== S.sid || !alive()) es.close();
      else if (es.readyState === EventSource.CLOSED && S.es === es) S.es = null;
    };
  }

  // Draft previews are kept per lane: the key is "lead" or a member's session id. The text is
  // the model's words before the engine has grounded any number; the committed entry replaces it.
  const laneKey = (agent) => (agent && agent !== "lead" ? agent : "lead");
  const boxFor = (key) => (key === "lead" ? (S.lane ? null : S.N.transcript) : key === S.lane ? S.N.laneTranscript : null);
  const laneLabel = (key) => {
    const lane = S.view && S.view.team && S.view.team.lanes.find((l) => l.agent_id === key);
    return lane ? lane.label : "Member";
  };

  function draft(key) {
    let d = S.drafts.get(key);
    if (!d) {
      d = { parts: [], turn: null, node: null, body: null };
      S.drafts.set(key, d);
    }
    return d;
  }

  function paintDraft(key) {
    const d = S.drafts.get(key);
    const chip = S.draftChips.get(key);
    if (chip) {
      const last = d ? [...d.parts].reverse().find((p) => p.text) : null;
      chip.textContent = last ? `… ${last.text.slice(-80)}` : "";
    }
    if (!d) return;
    const box = boxFor(key);
    if (!box) return;
    if (!d.node || d.node.parentNode !== box) {
      d.body = el("div", { class: "as-text" });
      d.node = el(
        "div",
        { class: "as-entry assistant as-live" },
        el("span", { class: "as-seq" }, "…"),
        el("div", { class: "as-body" }, el("div", { class: "as-who" }, key === "lead" ? "Assistant (draft)" : `${laneLabel(key)} (draft)`), d.body)
      );
      box.append(d.node);
    }
    d.body.replaceChildren(...d.parts.map((p) => (p.tool ? el("div", { class: "hint" }, `▶ ${toolText(p.tool)}`) : document.createTextNode(p.text))));
  }

  function clearLive(key = "lead") {
    const d = S.drafts.get(key);
    if (d && d.node && d.node.parentNode) d.node.remove();
    S.drafts.delete(key);
    const chip = S.draftChips.get(key);
    if (chip) chip.textContent = "";
  }

  function appendEntry(box, node, key = "lead") {
    const d = S.drafts.get(key);
    if (d && d.node && d.node.parentNode === box) box.insertBefore(node, d.node);
    else box.append(node);
  }

  function onLive(ev) {
    if (!ev || typeof ev.type !== "string") return;
    const key = laneKey(ev.agent);
    const box = boxFor(key);
    const atBottom = box ? box.scrollHeight - box.scrollTop - box.clientHeight < 40 : false;
    if (ev.type === "text_delta" || ev.type === "tool_start") {
      let d = draft(key);
      if (d.turn !== null && d.turn !== ev.turn) {
        clearLive(key);
        d = draft(key);
      }
      d.turn = ev.turn;
      if (ev.type === "text_delta" && typeof ev.text === "string") {
        const last = d.parts[d.parts.length - 1];
        if (last && last.text !== undefined) last.text += ev.text;
        else d.parts.push({ text: ev.text });
      } else if (ev.type === "tool_start") {
        d.parts.push({ tool: ev.tool });
      }
      paintDraft(key);
    } else if (ev.type === "discard") {
      clearLive(key);
    } else if (ev.type === "commit") {
      readSoon();
      if (key === "lead" && TERMINAL.has(ev.status)) closeStreamSoon();
    }
    if (box && atBottom) box.scrollTop = box.scrollHeight;
  }

  // A commit means the durable session advanced: read it with the normal GET, once per burst.
  function readSoon() {
    if (S.soon) return;
    S.soon = setTimeout(() => {
      S.soon = null;
      stopPolling();
      poll();
    }, 150);
  }

  function closeStreamSoon() {
    const es = S.es;
    setTimeout(() => {
      // A member may still be working after the lead's last commit: then the stream stays open.
      if (S.es === es && (!S.view || !S.view.team || S.view.team.finished)) {
        es.close();
        S.es = null;
      }
    }, 1000);
  }

  function steerState(seq, data) {
    const map = (S.view && S.view.steers_taken) || {};
    const taken = typeof map[seq] === "number" ? map[seq] : data.taken_turn;
    if (typeof taken === "number") return `read at step ${taken}`;
    const waiting = S.view && (S.view.status === "waiting_for_approval" || S.view.status === "waiting_for_job");
    return waiting ? "queued: read at the agent's next step, after you act or the job ends" : "queued";
  }

  function apply(v) {
    S.view = v;
    const box = S.N.transcript;
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    for (const e of v.transcript || []) {
      if (S.seen.has(e.seq)) continue;
      S.seen.add(e.seq);
      S.entries.push(e);
      if (LIVE_REPLACED_BY.has(e.kind)) clearLive("lead");
      appendEntry(box, entryNode(e), "lead");
    }
    for (const [seq, chip] of S.steerChips) chip.textContent = steerState(seq, {});
    if (S.sendBtn) S.sendBtn.textContent = STEERABLE.has(v.status) ? "Steer" : "Send";
    if (atBottom) box.scrollTop = box.scrollHeight;
    S.lastSeq = Math.max(S.lastSeq, v.last_seq || 0);
    renderHead(v);
    renderTeam(v);
    renderMode(v);
    renderLimit(v);
    renderApprovals(v);
    renderAnswer(v);
    renderFiles(v);
    if (!v.jobs_ready) S.resumed = false;
    else if (!S.resumed) {
      S.resumed = true; // once per jobs_ready episode
      attempt(async () => {
        const r = await api.post(`/agent/sessions/${S.sid}/resume`);
        apply(r);
        restart();
      });
    }
    const ca = v.client_action;
    if (ca && ca.kind === "upload" && ca.status === "ready") upload(ca);
  }

  // --- header: status, counters, jobs, cancel --------------------------------------------
  function renderHead(v) {
    const c = v.counters;
    const l = v.limits;
    const counter = (name, text) => el("div", { class: "as-counter" }, el("span", { class: "hint" }, name), el("span", { class: "val" }, text));
    const kids = [
      el("div", { class: "row" }, el("h3", { style: "margin:0" }, "Session"), el("span", { class: "id" }, v.session_id), el("div", { class: "spacer" }), statusBadge(v.status)),
      el("p", { class: "as-goal" }, v.goal),
      el(
        "div",
        { class: "as-counters" },
        counter("Tool calls", `${c.tool_calls} / ${l.max_tool_calls}`),
        counter("Costly calls", `${c.costly_tool_calls} / ${l.max_costly_tool_calls}`),
        counter("Estimated spend", `${money(c.estimated_spend_usd)} / ${money(l.max_estimated_spend_usd)}`),
        counter("Turns", `${c.converse_turns} / ${l.max_converse_turns}`)
      ),
    ];
    if (v.activity) kids.push(activityBlock(v.activity));
    if (v.plan && v.plan.length) {
      kids.push(label("Plan"), el("ol", { class: "as-plan" }, ...v.plan.map((s) => el("li", {}, s))));
    }
    if (v.status === "waiting_for_job") {
      kids.push(el("p", { class: "hint" }, "Waiting for the jobs below. No model call is open; the assistant resumes when they finish."));
    }
    if (v.running_jobs && v.running_jobs.length) {
      kids.push(
        label("Running jobs"),
        el("ul", { class: "as-list" }, ...v.running_jobs.map((j) => el("li", {}, el("span", { class: "id" }, j.execution_id), ` ${j.kind} · experiment `, el("span", { class: "id" }, j.experiment_id))))
      );
    }
    if (v.experiment_ids && v.experiment_ids.length) {
      kids.push(el("p", { class: "hint" }, "Experiments ", ...v.experiment_ids.map((id) => el("span", { class: "id" }, `${id} `))));
    }
    if (v.failure) {
      kids.push(
        el(
          "div",
          { class: "as-failure" },
          el("strong", {}, v.failure.category),
          el("span", {}, ` ${v.failure.message}`),
          v.retriable
            ? el("button", { class: "ghost", style: "margin-left:10px", onclick: () => attempt(async () => { apply(await api.post(`/agent/sessions/${S.sid}/resume`)); restart(); }) }, "Retry")
            : null
        )
      );
    }
    S.N.head.replaceChildren(...kids);
    const finished = v.status === "completed" || v.status === "cancelled";
    S.N.cancel.hidden = finished;
  }

  // --- activity: what is happening now, for how long, and where in the workflow -----------
  const PHASE_TEXT = {
    thinking: "Thinking",
    running_tool: "Running a step",
    waiting_for_approval: "Waiting for you",
    waiting_for_user: "Waiting for your answer",
    waiting_for_job: "SageMaker job running",
    ready_to_resume: "Resuming",
    uploading: "Uploading",
    stalled: "Not running",
    completed: "Finished",
    failed: "Failed",
    cancelled: "Cancelled",
  };

  function elapsed(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    if (m < 60) return `${m}m ${String(s % 60).padStart(2, "0")}s`;
    return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
  }

  function activityBlock(a) {
    // The server sends when the phase began; the age uses this browser's clock (re-rendered on
    // every poll). A small clock difference between server and browser only shifts the age.
    const age = (Date.now() - Date.parse(a.since)) / 1000;
    const limit = a.stuck_after_seconds;
    const stuck = limit !== null && limit !== undefined && age > limit;
    const ended = a.phase === "completed" || a.phase === "failed" || a.phase === "cancelled";
    const tone = stuck ? "fail" : ended ? (a.phase === "completed" ? "ok" : "fail") : "run";
    const stages = el(
      "ol",
      { class: "as-stages", "aria-label": "Workflow stages" },
      ...a.stages.map((s) => el("li", { class: `as-stage as-stage-${s.state}`, title: s.state }, s.name))
    );
    const now = el(
      "div",
      { class: `as-now as-now-${tone}`, role: "status" },
      badge(PHASE_TEXT[a.phase] || a.phase, tone),
      el("span", {}, ` ${a.detail}`),
      ended ? null : el("span", { class: "hint" }, ` · for ${elapsed(age)}`)
    );
    const kids = [stages, now];
    if (stuck) {
      kids.push(
        el(
          "div",
          { class: "as-stuck" },
          el("strong", {}, "This may be stuck. "),
          el("span", {}, stuckHint(a.phase)),
          a.phase === "waiting_for_job"
            ? null
            : el(
                "button",
                {
                  class: "ghost",
                  style: "margin-left:10px",
                  onclick: () =>
                    attempt(async () => {
                      apply(await api.post(`/agent/sessions/${S.sid}/resume`));
                      restart();
                    }),
                },
                "Resume"
              )
        )
      );
    }
    return el("div", { class: "as-activity" }, ...kids);
  }

  function stuckHint(phase) {
    switch (phase) {
      case "stalled":
        return "Nothing is driving this session, for example after a server restart. Resume continues it.";
      case "thinking":
        return "The model has not answered for a while. Check the server log, then Resume.";
      case "running_tool":
        return "A step has run for a long time. Check the server log for errors, then Resume.";
      case "uploading":
        return "The upload has not finished. Keep this page open, or pick the file again.";
      case "ready_to_resume":
        return "The jobs ended but the assistant did not continue. Resume continues it.";
      case "waiting_for_job":
        return "The job has run for hours. Check it in the SageMaker console; it may still be working.";
      default:
        return "Check the server log.";
    }
  }

  function cancelControls() {
    // Checked by default: a cancelled session should not leave paid SageMaker jobs running.
    const stopJobs = el("input", { type: "checkbox", checked: "true" });
    const jobsRow = el(
      "label",
      { class: "as-check" },
      stopJobs,
      el("span", {}, "Also stop the running SageMaker jobs (untick to let them finish)")
    );
    const box = el(
      "div",
      { class: "as-confirm", hidden: "true" },
      el("p", {}, "Cancel this session? Pending approvals are rejected and the assistant stops."),
      jobsRow,
      el(
        "div",
        { class: "row" },
        el(
          "button",
          {
            class: "ghost as-danger",
            onclick: () =>
              attempt(async () => {
                const v = await api.post(`/agent/sessions/${S.sid}/cancel`, { stop_jobs: stopJobs.checked });
                box.hidden = true;
                apply(v);
                restart();
              }),
          },
          "Cancel session"
        ),
        el("button", { class: "ghost", onclick: () => (box.hidden = true) }, "Keep running")
      )
    );
    const open = el(
      "button",
      {
        class: "ghost",
        onclick: () => {
          stopJobs.checked = false; // default: leave running jobs alone
          jobsRow.hidden = !(S.view && S.view.running_jobs && S.view.running_jobs.length);
          box.hidden = false;
        },
      },
      "Cancel session…"
    );
    return el("div", { class: "as-cancel" }, open, box);
  }

  // --- mode switch -----------------------------------------------------------------------
  function renderMode(v) {
    const allowed = Boolean(S.config.autopilot_allowed);
    const finished = v.status === "completed" || v.status === "cancelled";
    const key = [v.mode, v.autopilot_max_estimated_spend_usd, allowed, finished, v.limits.max_estimated_spend_usd].join("|");
    if (S.keys.mode === key) return;
    S.keys.mode = key;
    const cap = el("input", { type: "number", min: "0.01", step: "0.01", max: String(v.limits.max_estimated_spend_usd), placeholder: `≤ ${v.limits.max_estimated_spend_usd}`, style: "max-width:140px" });
    const capRow = el(
      "div",
      { class: "row as-cap", hidden: "true" },
      el("span", { class: "hint" }, "Max estimated spend (USD)"),
      cap,
      el(
        "button",
        {
          class: "primary",
          onclick: () => {
            const amount = Number(cap.value);
            if (!(amount > 0)) return toast("Enter a max spend above 0.", true);
            setMode("autopilot", amount);
          },
        },
        "Enable Autopilot"
      )
    );
    const isAuto = v.mode === "autopilot";
    const seg = (name, on, onclick, disabled) =>
      el("button", { class: `as-seg${on ? " on" : ""}`, "aria-pressed": on ? "true" : "false", disabled: disabled ? "true" : null, onclick }, name);
    S.N.mode.replaceChildren(
      el("h3", {}, "Mode"),
      el(
        "div",
        { class: "row" },
        el(
          "div",
          { class: "as-switch", role: "group", "aria-label": "Mode" },
          seg("Supervised", !isAuto, () => !isAuto || setMode("supervised"), finished),
          seg("Autopilot", isAuto, () => { capRow.hidden = false; cap.focus(); }, finished || !allowed)
        ),
        isAuto && v.autopilot_max_estimated_spend_usd != null
          ? el("span", { class: "hint" }, "Max estimated spend ", el("span", { class: "val" }, money(v.autopilot_max_estimated_spend_usd)))
          : null
      ),
      capRow,
      el(
        "p",
        { class: "hint", style: "margin-top:10px" },
        allowed
          ? "Supervised: every step that changes or costs something waits for you. Autopilot: those steps run without asking, up to the spend you set."
          : "Supervised: every step that changes or costs something waits for you. Autopilot is turned off on this deployment."
      )
    );
  }

  function setMode(mode, maxSpend) {
    return attempt(async () => {
      const body = { mode };
      if (mode === "autopilot") body.max_estimated_spend_usd = maxSpend;
      apply(await api.post(`/agent/sessions/${S.sid}/mode`, body));
      restart();
    });
  }

  // --- limit stop ------------------------------------------------------------------------
  function reachedLimit(v) {
    if (v.status !== "waiting_for_user") return null;
    for (let i = S.entries.length - 1; i >= 0; i--) {
      const e = S.entries[i];
      if (e.kind === "limit_stop") return typeof (e.data || {}).limit === "string" ? e : null;
      if (e.kind === "user_message" || (e.kind === "status" && (e.data || {}).status === "running")) return null;
    }
    return null;
  }

  function renderLimit(v) {
    const stop = reachedLimit(v);
    const key = stop ? String(stop.seq) : "";
    if (S.keys.limit === key) return;
    S.keys.limit = key;
    S.N.limit.hidden = !stop;
    if (!stop) return S.N.limit.replaceChildren();
    const name = stop.data.limit;
    const amount = el("input", { type: "number", min: "0", step: "any", style: "max-width:140px" });
    S.N.limit.replaceChildren(
      el("h3", {}, "Session limit reached"),
      el("p", {}, "Stopped at ", el("span", { class: "id" }, name), stop.text ? ` — ${stop.text}` : ""),
      el(
        "div",
        { class: "row" },
        el("span", { class: "hint" }, "Raise by"),
        amount,
        el(
          "button",
          {
            class: "primary",
            onclick: () =>
              attempt(async () => {
                const n = Number(amount.value);
                if (!(n > 0)) return toast("Enter an amount above 0.", true);
                apply(await api.post(`/agent/sessions/${S.sid}/limits/continue`, { limit: name, amount: n }));
                restart();
              }),
          },
          "Raise and continue"
        )
      )
    );
  }

  // --- team: lane strip, review panel, wake -----------------------------------------------
  const ROLE_TEXT = { lead: "Lead", worker: "Worker", reviewer: "Reviewer", critic: "Critic" };
  const CRITIC_ITEM_TEXT = {
    leakage: "Leakage screen",
    baseline: "Baseline compared",
    split: "Split and held-out metric",
    metric: "Metric fits the task",
    fair_comparison: "Fair comparison",
    unverified_numbers: "Unverified numbers",
    leakage_risk: "Leakage risk handled",
    baseline_planned: "Baseline planned",
  };
  const CRITIC_VERDICT_TEXT = { ok: "ok", concern: "concern", no_evidence: "no evidence" };
  const CRITIC_VERDICT_CLS = { ok: "ok", concern: "fail", no_evidence: "" };
  const VERDICT_CLS = { supported: "ok", unsupported: "fail", contradicted: "fail" };

  function laneCard(la) {
    const selected = (la.role === "lead" ? null : la.agent_id) === S.lane;
    const open = (la.pending_approvals || []).length;
    const draftHint = el("div", { class: "hint as-lane-draft" });
    S.draftChips.set(la.role === "lead" ? "lead" : la.agent_id, draftHint);
    return el(
      "button",
      {
        class: `as-lane${selected ? " is-selected" : ""}`,
        "aria-pressed": String(selected),
        title: "Show this agent's transcript",
        onclick: () => selectLane(la.role === "lead" ? null : la.agent_id),
      },
      el("div", { class: "as-lane-head" }, el("span", { class: `as-dot as-dot-${DOT[la.status] || "run"}`, "aria-hidden": "true" }), el("strong", {}, la.label), badge(ROLE_TEXT[la.role] || la.role)),
      el("div", { class: "hint" }, la.model_id || "default model"),
      el("div", { class: "as-lane-row" }, `${STATUS_TEXT[la.status] || la.status} · ${la.stage}`),
      el("div", { class: "as-lane-row" }, "Turns ", el("span", { class: "val" }, String(la.turns)), " · spend ", el("span", { class: "val" }, money(la.spend_usd))),
      open ? badge(`${open} approval${open > 1 ? "s" : ""}`, "run") : null,
      draftHint
    );
  }

  function renderTeam(v) {
    const t = v.team;
    const N = S.N;
    N.lanes.hidden = !t;
    N.wake.hidden = !(t && t.wake_pending);
    if (!t) {
      N.review.hidden = true;
      N.critic.hidden = true;
      N.planCritic.hidden = true;
      delete S.keys.critic; // a hidden panel keeps no cache: it is rebuilt when it shows again
      delete S.keys.planCritic;
      return;
    }
    if (S.lane && !t.lanes.some((l) => l.agent_id === S.lane)) selectLane(null);
    const laneKeyStr = JSON.stringify([S.lane, t.lanes.map((l) => [l.agent_id, l.status, l.stage, l.turns, l.spend_usd, (l.pending_approvals || []).length])]);
    if (S.keys.lanes !== laneKeyStr) {
      S.keys.lanes = laneKeyStr;
      S.draftChips = new Map();
      N.lanes.replaceChildren(
        el("div", { class: "row" }, el("h3", { style: "margin:0" }, "Team"), el("div", { class: "spacer" }), el("span", { class: "hint" }, "Team spend "), el("span", { class: "val" }, money(t.spend_usd)), el("span", { class: "hint" }, ` of ${money(t.limit_usd)} (one shared cap)`)),
        el("div", { class: "as-lanes" }, ...t.lanes.map(laneCard))
      );
      for (const key of S.drafts.keys()) paintDraft(key);
    }
    const sel = t.lanes.find((l) => l.agent_id === S.lane);
    N.laneNote.hidden = !sel;
    N.laneNote.textContent = sel ? `You are reading ${sel.label}. A message you send goes to the lead.` : "";
    renderWake(t);
    renderReview(t);
    renderCritic(t);
    renderPlanCritic(t);
  }

  // The critic is advisory: it never blocks or approves. Every number in a note that no engine
  // result holds is marked, like the review's claims.
  function renderCriticPanel(node, name, c, cfg) {
    const key = JSON.stringify(c || null);
    node.hidden = !c || c.state === "none";
    if (node.hidden) {
      delete S.keys[name];
      return;
    }
    if (S.keys[name] === key) return;
    S.keys[name] = key;
    const stateText = cfg.states[c.state] || c.state;
    const marked = (nums) => ((nums || []).length ? el("span", { class: "badge fail", title: "Numbers that no engine result contains" }, `⚠ unverified: ${nums.join(", ")}`) : null);
    node.replaceChildren(
      el("h3", { style: "margin-top:0" }, cfg.title, " ", badge(cfg.badge)),
      el("p", {}, stateText),
      c.same_model ? el("p", { class: "as-failure" }, "The critic uses the same model family as the lead or a worker, so the objection is weaker.") : null,
      c.items.length
        ? el(
            "table",
            {},
            el("thead", {}, el("tr", {}, el("th", {}, "Check"), el("th", {}, "Verdict"), el("th", {}, "Note"))),
            el(
              "tbody",
              {},
              ...c.items.map((x) =>
                el(
                  "tr",
                  { class: x.verdict === "concern" ? "as-concern" : "" },
                  el("td", {}, CRITIC_ITEM_TEXT[x.item] || x.item),
                  el("td", {}, badge(CRITIC_VERDICT_TEXT[x.verdict] || x.verdict, CRITIC_VERDICT_CLS[x.verdict] || "")),
                  el("td", { class: "as-untrusted" }, x.note || "", marked(x.unverified_numbers))
                )
              )
            )
          )
        : null,
      c.strongest_objection
        ? el("div", {}, label("Strongest objection"), el("p", { class: "as-untrusted" }, c.strongest_objection, marked(c.objection_unverified_numbers)), el("p", { class: "hint" }, `${cfg.change} ${c.would_change_pick}`))
        : null
    );
  }

  function renderCritic(t) {
    renderCriticPanel(S.N.critic, "critic", t.critic, {
      title: "Critic",
      badge: "advisory",
      change: "Would it change the pick?",
      states: {
        running: "The critic is arguing against the pick.",
        done: "The critic is finished. It is advisory: it did not change anything.",
        failed: "The critic did not finish, so the pick was not argued against.",
      },
    });
  }

  // The plan critic reads the plan before any worker starts. It can hold the worker card until
  // you approve; it cannot start or approve anything itself.
  function renderPlanCritic(t) {
    renderCriticPanel(S.N.planCritic, "planCritic", t.plan_critic, {
      title: "Plan critic",
      badge: "can hold the start",
      change: "Would it change the plan?",
      states: {
        running: "The plan critic is reading the plan.",
        done: "The plan critic is finished. If it objects, the worker card waits for you.",
        failed: "The plan critic did not finish, so nothing was held.",
      },
    });
  }

  function renderWake(t) {
    const N = S.N;
    if (!t.wake_pending) return;
    if (N.wake.childElementCount) return;
    N.wake.replaceChildren(
      el(
        "div",
        { class: "row" },
        el("strong", {}, "Waiting for you: the workers finished."),
        el("div", { class: "spacer" }),
        el(
          "button",
          {
            class: "primary",
            onclick: () =>
              attempt(async () => {
                N.wake.replaceChildren();
                apply(await api.post(`/agent/sessions/${S.sid}/resume`));
                restart();
              }),
          },
          "Continue"
        )
      ),
      el("p", { class: "hint" }, "The server does not restart the lead by itself. Continue lets it read the workers' reports and start the review.")
    );
  }

  function renderReview(t) {
    const N = S.N;
    const r = t.review;
    const key = JSON.stringify(r);
    N.review.hidden = r.state === "none" && !r.verdicts.length;
    if (N.review.hidden || S.keys.review === key) return;
    S.keys.review = key;
    const stateText =
      {
        running: "The reviewer is checking the claims.",
        done: "The review is finished.",
        failed: "The review did not finish: no verdicts were given, so these claims were not checked.",
        none: "",
      }[r.state] || r.state;
    N.review.replaceChildren(
      el("h3", { style: "margin-top:0" }, "Independent review"),
      el("p", {}, stateText),
      r.same_model ? el("p", { class: "as-failure" }, "The reviewer uses the same model family as a worker, so this check is weaker.") : null,
      r.verdicts.length
        ? el(
            "table",
            {},
            el("thead", {}, el("tr", {}, el("th", {}, "Worker"), el("th", {}, "Claim"), el("th", {}, "Verdict"))),
            el("tbody", {}, ...r.verdicts.map((x) => el("tr", {}, el("td", {}, x.label || ""), el("td", { class: "as-untrusted" }, x.text || x.claim_id, (x.unverified_numbers || []).length ? el("span", { class: "badge fail", title: "Numbers in this claim that no tool result of the worker contains" }, `⚠ unverified: ${x.unverified_numbers.join(", ")}`) : null), el("td", {}, badge(x.verdict, VERDICT_CLS[x.verdict] || "")))))
          )
        : null
    );
  }

  // --- approvals -------------------------------------------------------------------------
  const shownHash = (a) => (a.status === "edit_proposed" && a.edited_hash ? a.edited_hash : a.args_hash);

  // Cards of the lead and of every member. A member's card is marked with its lane label and is
  // decided through the lead (the server checks the member against the lead and the owner).
  function allPending(v) {
    const own = (v.pending_approvals || []).map((a) => ({ ...a }));
    const lanes = v.team ? v.team.lanes.filter((l) => l.role !== "lead") : [];
    for (const lane of lanes) for (const a of lane.pending_approvals || []) own.push({ ...a, _agent: lane.agent_id, _lane: lane.label });
    return own;
  }

  function renderApprovals(v) {
    const pending = allPending(v);
    const panel = S.N.approvals;
    panel.hidden = !pending.length;
    const ids = new Set();
    const cards = pending.map((a) => {
      const key = `${a.approval_id}|${a.status}|${a.edited_hash || ""}|${a.args_hash}`;
      ids.add(key);
      if (!S.cards.has(key)) S.cards.set(key, approvalCard(a));
      return S.cards.get(key);
    });
    for (const k of [...S.cards.keys()]) if (!ids.has(k)) S.cards.delete(k);
    const batchKey = pending.map((a) => `${a.approval_id}:${shownHash(a)}`).join(",");
    if (S.keys.approvals === batchKey && panel.childElementCount) return;
    S.keys.approvals = batchKey;
    const shown = pending.slice(0, MAX_BATCH);
    panel.replaceChildren(
      el(
        "div",
        { class: "row" },
        el("h3", { style: "margin:0" }, `Approval needed (${pending.length})`),
        el("div", { class: "spacer" }),
        pending.length > 1
          ? el(
              "button",
              {
                class: "ghost",
                onclick: () =>
                  attempt(async () => {
                    // One request per lane: the batch route takes one agent_id.
                    const groups = new Map();
                    for (const a of shown) {
                      const g = groups.get(a._agent || "") || [];
                      g.push({ approval_id: a.approval_id, args_hash: shownHash(a) });
                      groups.set(a._agent || "", g);
                    }
                    for (const [agent, items] of groups) {
                      apply(await api.post(`/agent/sessions/${S.sid}/approvals/batch`, agent ? { items, agent_id: agent } : { items }));
                    }
                    restart();
                  }),
              },
              `Approve the ${shown.length} shown`
            )
          : null
      ),
      ...cards
    );
  }

  function approvalCard(a) {
    const hash = shownHash(a);
    const edited = a.status === "edit_proposed";
    const reason = el("input", { placeholder: "Reason (optional, sent with a rejection)" });
    const editor = el("textarea", { rows: "8", class: "as-code" });
    editor.value = json(a.edited_arguments || a.arguments);
    const editBox = el(
      "div",
      { class: "as-edit", hidden: "true" },
      label("Edit the arguments (JSON object)"),
      editor,
      el(
        "div",
        { class: "row" },
        el(
          "button",
          {
            class: "ghost",
            onclick: () => {
              let parsed;
              try {
                parsed = JSON.parse(editor.value);
              } catch (err) {
                return toast("The edited arguments are not valid JSON.", true);
              }
              if (!isObj(parsed)) return toast("The edited arguments must be a JSON object.", true);
              decide(a, "edit", { edited_args: parsed });
            },
          },
          "Propose edit"
        ),
        el("span", { class: "hint" }, "After an edit, approve again to run the edited arguments.")
      )
    );
    const kids = [
      el("div", { class: "row" }, a._lane ? badge(`from ${a._lane}`, "run") : null, el("strong", { class: "as-tool" }, a.tool), badge(a.kind), edited ? badge("edit awaiting your approval", "run") : null, el("div", { class: "spacer" }), el("span", { class: "id" }, a.approval_id)),
      label(edited ? "Original arguments" : "Arguments"),
      pre(a.arguments),
    ];
    if (edited && a.edited_arguments) kids.push(label("Edited arguments (these run if you approve)"), pre(a.edited_arguments));
    kids.push(label("Rationale (written by the model)"), el("p", { class: "as-untrusted" }, a.rationale || "—"));
    kids.push(
      el(
        "p",
        {},
        "Estimate ",
        a.estimate_usd === null || a.estimate_usd === undefined ? el("span", { class: "hint" }, "no estimate available") : el("span", { class: "val" }, money(a.estimate_usd)),
        a.estimate_basis ? el("span", { class: "hint" }, ` (${a.estimate_basis})`) : null
      )
    );
    if (a.review && a.review.plan_critic && a.review.plan_critic.held) kids.push(planObjectsBlock(a.review.plan_critic));
    if (a.review) kids.push(reviewBlock(a.review));
    kids.push(el("p", { class: "hint" }, "Arguments hash ", el("span", { class: "id" }, hash), " · expires ", el("span", { class: "id" }, a.expires_at)));
    kids.push(
      el(
        "div",
        { class: "row as-actions" },
        el("button", { class: "primary", onclick: () => decide(a, "approve") }, edited ? "Approve edited" : "Approve"),
        el("button", { class: "ghost as-danger", onclick: () => decide(a, "reject", reason.value ? { reason: reason.value } : {}) }, "Reject"),
        el("button", { class: "ghost", onclick: () => (editBox.hidden = !editBox.hidden) }, "Edit…"),
        reason
      ),
      editBox
    );
    return el("div", { class: "as-card" }, ...kids);
  }

  // The start card the plan critic holds. Every value goes in as text, never as markup.
  function planObjectsBlock(pc) {
    const concerns = (pc.items || []).filter((x) => x.verdict === "concern");
    return el(
      "div",
      { class: "as-review as-concern" },
      el("h3", { style: "margin-top:0" }, "Critic objects ", badge("held for you", "fail")),
      el("p", {}, "The plan critic found a concern. Nothing starts until you approve anyway or reject; a rejection tells the lead to revise."),
      ...concerns.map((x) => el("p", { class: "as-untrusted" }, `${CRITIC_ITEM_TEXT[x.item] || x.item}: ${x.note || ""}`)),
      pc.strongest_objection ? el("p", { class: "as-untrusted" }, `Strongest objection: ${pc.strongest_objection}`) : null,
      pc.same_model ? el("p", { class: "as-failure" }, "The critic uses the same model family as the lead or a worker, so the objection is weaker.") : null
    );
  }

  function reviewBlock(review) {
    const rows = Object.keys(review)
      .filter((k) => k !== "content" && k !== "plan_critic")
      .sort()
      .map((k) => el("tr", {}, el("td", {}, REVIEW_LABELS[k] || k), el("td", { class: "id" }, Array.isArray(review[k]) ? review[k].map(cell).join("; ") : cell(review[k]))));
    return el(
      "div",
      { class: "as-review" },
      label("Review"),
      rows.length ? el("table", {}, el("tbody", {}, ...rows)) : null,
      "content" in review ? el("div", {}, label("Script"), pre(String(review.content))) : null
    );
  }

  function decide(a, decision, extra = {}) {
    return attempt(async () => {
      const body = { decision, args_hash: shownHash(a), ...extra };
      if (a._agent) body.agent_id = a._agent;
      apply(await api.post(`/agent/sessions/${S.sid}/approvals/${a.approval_id}`, body));
      restart();
    });
  }

  // --- transcript ------------------------------------------------------------------------
  // Each entry reads as one plain sentence. The raw data stays one click away under "Details",
  // so nothing is hidden, only folded. Every value still goes in as text, never as markup.
  const TOOL_TEXT = {
    submit_plan: "Make a plan",
    ask_user: "Ask you a question",
    list_datasets: "List the uploaded datasets",
    list_experiments: "List your experiments",
    request_local_upload: "Upload your file",
    get_experiment: "Read the experiment",
    create_experiment: "Create the experiment and run EDA",
    get_eda_summary: "Read the EDA results",
    get_leakage_findings: "Read the leakage findings",
    set_business_context: "Save the business context",
    get_business_context: "Read the business context",
    investigate_leakage: "Check the features for leakage",
    get_leakage_investigation: "Read the leakage check",
    get_feature_review: "Read the feature review",
    propose_features: "Suggest new features",
    get_feature_proposals: "Read the suggested features",
    define_derived_features: "Define new features",
    approve_features: "Approve features and profile them",
    decide_features: "Choose the features to train on",
    preflight_check: "Check the experiment before training",
    start_training: "Train models",
    rerun_training: "Train again with the same settings",
    get_training_status: "Check training progress",
    get_execution_status: "Check a job",
    get_comparison: "Read the model comparison",
    get_threshold_analysis: "Read the threshold analysis",
    list_model_versions: "List the model versions",
    start_validation: "Validate models on another dataset",
    get_validation: "Read the validation",
    start_holdout_evaluation: "Score models on a held-out dataset",
    get_holdout_evaluation: "Read the held-out results",
    start_ablation: "Retrain without each chosen feature",
    get_ablation: "Read the ablation results",
    draft_free_form_script: "Write a custom script",
    start_free_form_run: "Run the custom script",
    get_free_form_run: "Read the custom script run",
    list_free_form_runs: "List the custom script runs",
    compare_free_form: "Compare the custom script runs",
    interpret_results: "Explain the results",
    generate_report: "Make the report",
    get_report: "Read the report",
    save_pipeline: "Save the model as a pipeline",
    list_pipelines: "List the saved pipelines",
    get_pipeline: "Read a saved pipeline",
    score_dataset: "Score a dataset with a pipeline",
    get_scoring: "Read the scoring results",
  };
  const toolText = (name) => TOOL_TEXT[name] || String(name || "a step").replace(/_/g, " ");

  // Keyed by the reasons backend/agent/policy.py gives.
  const WHY_APPROVAL = {
    costly: "it starts a paid SageMaker job",
    script_run: "it runs a custom script",
    first_upload: "it sends your file to S3",
    protected_action: "it is a protected action",
    config_change: "it changes the experiment's settings",
    no_grant: "Autopilot has no spending limit set",
    estimate_unavailable: "its cost cannot be estimated",
    spend_cap: "it would go over the Autopilot spending limit",
    guard_refused_before: "a safety check refused a step earlier",
    team_start: "it starts team members that run paid model calls",
    default_require_approval: "it needs your OK",
  };

  // A few values worth showing in one line, from a tool's result. Ids and storage paths are left
  // to Details. Numbers are shown as the platform computed them.
  const HIGHLIGHT_KEYS = [
    ["status", "status"],
    ["best_model", "best model"],
    ["primary_metric", "metric"],
    ["best_score", "best score"],
    ["row_count", "rows"],
    ["count", "found"],
    ["version", "version"],
    ["target_column", "target"],
    ["problem_type", "problem"],
    ["evaluation_mode", "evaluation"],
  ];
  function highlights(view) {
    if (!isObj(view)) return "";
    const parts = [];
    for (const [key, name] of HIGHLIGHT_KEYS) {
      const v = view[key];
      if (isScalar(v) && v !== null && v !== "") parts.push(`${name}: ${typeof v === "number" ? +v.toFixed(4) : v}`);
    }
    if (Array.isArray(view.requested_models) && view.requested_models.length) parts.push(`models: ${view.requested_models.join(", ")}`);
    return parts.slice(0, 5).join(" · ");
  }

  function errorMessage(view) {
    const err = isObj(view) && isObj(view.error) ? view.error : null;
    return err && typeof err.message === "string" ? err.message : "";
  }

  const details = (value) =>
    value && (typeof value !== "object" || Object.keys(value).length)
      ? el("details", { class: "as-details" }, el("summary", { class: "hint" }, "Details"), pre(value))
      : null;

  function entryNode(e) {
    const data = e.data || {};
    const seq = el("span", { class: "as-seq" }, String(e.seq));
    const row = (cls, ...kids) => el("div", { class: `as-entry ${cls}` }, seq, el("div", { class: "as-body" }, ...kids));
    const line = (mark, text, hint) =>
      el("div", { class: "as-line" }, el("span", { class: "as-mark", "aria-hidden": "true" }, mark), el("span", {}, text), hint ? el("span", { class: "hint" }, ` ${hint}`) : null);
    switch (e.kind) {
      case "user_message": {
        if (!data.steer) return row("user", el("div", { class: "as-who" }, "You"), el("div", { class: "as-text" }, e.text || ""));
        const chip = el("span", { class: "as-steer-state" }, steerState(e.seq, data));
        S.steerChips.set(e.seq, chip);
        return row("user", el("div", { class: "as-who" }, "You (steer) ", chip), el("div", { class: "as-text" }, e.text || ""));
      }
      case "assistant_text":
        return row("assistant", el("div", { class: "as-who" }, "Assistant"), el("div", { class: "as-text" }, e.text || ""));
      case "plan":
        return row("event", el("div", { class: "as-who" }, "Plan"), el("ol", { class: "as-plan" }, ...(data.steps || []).map((s) => el("li", {}, String(s)))));
      case "tool_call":
        return row("tool", line("▶", toolText(data.tool)), details("arguments" in data ? data.arguments : data));
      case "tool_result": {
        const name = toolText(data.tool);
        const view = data.model_view;
        const state = data.state;
        if (state === "succeeded") return row("tool", line("✓", `Done: ${name}.`, highlights(view)), details(view));
        const why = errorMessage(view) || e.text || (data.error_code ? `Error ${data.error_code}.` : "");
        const verb = { rejected: "You rejected", refused: "Not run", deferred: "Postponed", cancelled: "Cancelled", unknown_outcome: "Unclear outcome" }[state] || "Failed";
        return row("error", line("✗", `${verb}: ${name}.`, why), details(view));
      }
      case "approval_request": {
        const why = WHY_APPROVAL[data.reason] || "it needs your OK";
        return row("attention", line("⏸", `Waiting for your approval: ${toolText(data.tool)}.`, `Asked because ${why}. Use the card above.`));
      }
      case "approval_decision": {
        const name = toolText(data.tool);
        if (data.status === "expired") return row("event", line("⌛", `The approval expired: ${name}.`, "Ask the assistant to try again."));
        const text = { approve: `You approved: ${name}.`, reject: `You rejected: ${name}.`, edit: `You edited the settings of: ${name}.` }[data.decision];
        return row("event", line(data.decision === "reject" ? "✗" : "✓", text || `Decision on ${name}: ${data.status || "recorded"}.`));
      }
      case "status": {
        if (typeof data.local_files === "number") return row("event", line("•", `Shared the details of ${data.local_files} file(s).`));
        const text = STATUS_TEXT[data.status] || String(data.status || "").replace(/_/g, " ");
        return row("event", line("•", `Status: ${text}.`));
      }
      case "mode": {
        const mode = data.mode === "autopilot" ? "Autopilot (runs steps without asking, within the limit)" : "Supervised (asks before each paid step)";
        return row("event", line("•", `Mode: ${mode}.`));
      }
      case "limit_stop":
        return row("error", line("■", `Stopped at a limit: ${e.text || data.limit || ""}`));
      case "job_update":
        return row("event", line("•", e.text || "A job changed state."));
      case "final_answer":
        return row("event", line("•", "The answer is ready. It is shown below."));
      case "error":
        return row("error", line("!", e.text || "Something went wrong."), details(data));
      default: {
        const name = String(e.kind || "event").replace(/_/g, " ");
        return row("event", line("•", e.text || name), details(data));
      }
    }
  }

  // --- final answer ----------------------------------------------------------------------
  function renderAnswer(v) {
    const fa = v.final_answer;
    const key = fa ? JSON.stringify(fa) : "";
    if (S.keys.answer === key) return;
    S.keys.answer = key;
    S.N.answer.hidden = !fa;
    if (!fa) return S.N.answer.replaceChildren();
    const kids = [
      el(
        "div",
        { class: "row" },
        el("h3", { style: "margin:0" }, "Answer"),
        el("div", { class: "spacer" }),
        ...(fa.labels || []).map((l) => badge(l, l === "Advisory" ? "as-advisory" : ""))
      ),
      ...(fa.sentences || []).map(sentenceNode),
    ];
    for (const block of fa.verbatim || []) {
      kids.push(
        el(
          "div",
          { class: "as-verbatim" },
          el("div", { class: "row" }, el("strong", {}, block.title), el("span", { class: "id" }, `from ${block.tool_call_id}`), el("span", { class: "hint" }, "verbatim from the stored result")),
          dataNode(block.content)
        )
      );
    }
    if (fa.notes && fa.notes.length) kids.push(el("ul", { class: "as-notes" }, ...fa.notes.map((n) => el("li", {}, n))));
    S.N.answer.replaceChildren(...kids);
  }

  function attrTag(a) {
    const source = a.experiment_id || a.tool_call_id;
    const where = `${source} · ${a.path}${a.artifact_ref ? ` · ${a.artifact_ref}` : ""}`;
    return el(
      "span",
      { class: "as-attr", title: where },
      `${source} · ${a.path}`,
      a.metric_label ? el("span", { class: `as-metric ${a.metric_label}` }, a.metric_label === "self_reported" ? "self-reported" : "engine") : null
    );
  }

  function sentenceNode(s) {
    let text = s.text || "";
    const flagged = s.status === "unverified" || s.status === "overclaim";
    const marker = `[${s.status}] `;
    if (flagged && text.startsWith(marker)) text = text.slice(marker.length);
    const p = el("p", { class: `as-sentence ${s.status}` });
    if (flagged) p.append(badge(s.status, "as-warn"), " ");
    let cursor = 0;
    let last = null;
    const unplaced = [];
    for (const a of s.attributions || []) {
      const at = a.value_text ? text.indexOf(a.value_text, cursor) : -1;
      if (at < 0) {
        if (last !== null && a.value_text === last) p.append(attrTag(a)); // another source for the same number
        else unplaced.push(a);
        continue;
      }
      p.append(text.slice(cursor, at), el("span", { class: "as-num" }, a.value_text), attrTag(a));
      cursor = at + a.value_text.length;
      last = a.value_text;
    }
    p.append(text.slice(cursor));
    for (const a of unplaced) p.append(" ", el("span", { class: "as-num" }, a.value_text), attrTag(a));
    return p;
  }

  function dataNode(v) {
    if (Array.isArray(v) && v.length && v.every(isObj)) {
      const cols = [...new Set(v.flatMap((r) => Object.keys(r)))].slice(0, 40);
      return el(
        "div",
        { class: "as-scroll" },
        el(
          "table",
          {},
          el("thead", {}, el("tr", {}, ...cols.map((c) => el("th", {}, c)))),
          el("tbody", {}, ...v.map((r) => el("tr", {}, ...cols.map((c) => el("td", { class: typeof r[c] === "number" ? "num" : "" }, cell(r[c]))))))
        )
      );
    }
    if (isObj(v) && Object.values(v).every(isScalar)) {
      return el("table", {}, el("tbody", {}, ...Object.entries(v).map(([k, x]) => el("tr", {}, el("td", {}, k), el("td", { class: typeof x === "number" ? "num" : "" }, cell(x))))));
    }
    if (isObj(v)) {
      return el("div", {}, ...Object.entries(v).map(([k, x]) => el("div", { class: "as-vblock" }, label(k), dataNode(x))));
    }
    if (isScalar(v)) return el("span", { class: "as-num" }, cell(v));
    return pre(v);
  }

  // --- local files and uploads -----------------------------------------------------------
  async function sha256Hex(file) {
    const bytes = new Uint8Array(await file.arrayBuffer());
    // crypto.subtle exists only in a secure context (HTTPS or localhost). On plain HTTP by host
    // name it is undefined, so fall back to a plain-JavaScript SHA-256 (same result, slower).
    if (globalThis.crypto && crypto.subtle && typeof crypto.subtle.digest === "function") {
      const digest = await crypto.subtle.digest("SHA-256", bytes);
      return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
    }
    return sha256Fallback(bytes);
  }

  // FIPS 180-4 SHA-256 over a byte array. Used only when crypto.subtle is unavailable.
  function sha256Fallback(bytes) {
    const K = new Uint32Array([
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]);
    const H = new Uint32Array([
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]);
    const bitLen = bytes.length * 8;
    const padded = new Uint8Array(((bytes.length + 9 + 63) >> 6) << 6);
    padded.set(bytes);
    padded[bytes.length] = 0x80;
    const view = new DataView(padded.buffer);
    view.setUint32(padded.length - 8, Math.floor(bitLen / 0x100000000));
    view.setUint32(padded.length - 4, bitLen >>> 0);
    const W = new Uint32Array(64);
    const rotr = (x, n) => (x >>> n) | (x << (32 - n));
    for (let off = 0; off < padded.length; off += 64) {
      for (let i = 0; i < 16; i++) W[i] = view.getUint32(off + i * 4);
      for (let i = 16; i < 64; i++) {
        const s0 = rotr(W[i - 15], 7) ^ rotr(W[i - 15], 18) ^ (W[i - 15] >>> 3);
        const s1 = rotr(W[i - 2], 17) ^ rotr(W[i - 2], 19) ^ (W[i - 2] >>> 10);
        W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
      }
      let [a, b, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i++) {
        const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const t1 = (h + S1 + ((e & f) ^ (~e & g)) + K[i] + W[i]) >>> 0;
        const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const t2 = (S0 + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0;
        d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    return [...H].map((x) => x.toString(16).padStart(8, "0")).join("");
  }

  const isoSeconds = (ms) => new Date(ms).toISOString().replace(/\.\d{3}Z$/, "Z");

  function filePicker() {
    const input = el("input", { type: "file", accept: ".csv,.parquet", multiple: "true" });
    const status = el("span", { class: "hint" });
    const share = el(
      "button",
      {
        class: "primary",
        onclick: () =>
          attempt(async () => {
            const picked = [...input.files]
              .filter((f) => /\.(csv|parquet)$/i.test(f.name))
              .sort((x, y) => (x.name < y.name ? -1 : x.name > y.name ? 1 : 0));
            if (!picked.length) return toast("Pick a .csv or .parquet file.", true);
            share.disabled = true;
            try {
              status.textContent = "Computing SHA-256…";
              const manifest = [];
              for (const f of picked.slice(0, MAX_FILES)) {
                const sha = await sha256Hex(f);
                S.files.set(fileKey(f.name, sha), f);
                manifest.push({ name: f.name, size_bytes: f.size, modified_at: isoSeconds(f.lastModified), sha256: sha });
              }
              // Picked again for an upload the page could no longer perform: just upload it.
              if (S.missing && S.files.has(S.missing.key)) {
                const action = S.view && S.view.client_action;
                S.missing = null;
                S.uploadNote = "";
                status.textContent = "";
                if (action) {
                  S.uploads.delete(action.action_id);
                  upload(action);
                }
                return;
              }
              const v = await api.post(`/agent/sessions/${S.sid}/local-files`, { files: manifest });
              status.textContent = picked.length > MAX_FILES ? `Shared the first ${MAX_FILES} of ${picked.length} files.` : `Shared ${manifest.length} file(s).`;
              apply(v);
              restart();
            } finally {
              share.disabled = false;
            }
          }),
      },
      "Share file details"
    );
    return el(
      "div",
      { class: "as-picker" },
      el("div", { class: "row" }, input, share, status),
      el("p", { class: "hint" }, "Only each file's name, size, modified time and SHA-256 are sent now. The file itself is uploaded only after you approve the upload.")
    );
  }

  function renderFiles(v) {
    const kids = [];
    if (v.datasets && v.datasets.length) {
      kids.push(
        label("Datasets in this session"),
        el(
          "table",
          {},
          el("thead", {}, el("tr", {}, el("th", {}, "File"), el("th", {}, "Format"), el("th", { class: "num" }, "Bytes"), el("th", { class: "num" }, "Rows"), el("th", { class: "num" }, "Columns"))),
          el(
            "tbody",
            {},
            ...v.datasets.map((d) =>
              el("tr", {}, el("td", {}, d.filename), el("td", { class: "id" }, d.file_format), el("td", { class: "num" }, cell(d.size_bytes)), el("td", { class: "num" }, cell(d.row_count)), el("td", { class: "num" }, cell(d.column_count)))
            )
          )
        )
      );
    }
    const ca = v.client_action;
    if (ca && ca.status === "ready") kids.push(el("p", { class: "hint" }, "Upload approved. ", S.uploadNote || "Uploading…"));
    else if (S.uploadNote) kids.push(el("p", { class: "hint" }, S.uploadNote));
    if (S.failedAction && ca && ca.action_id === S.failedAction.action_id && ca.status === "ready") {
      kids.push(
        el(
          "button",
          {
            class: "ghost",
            onclick: () => {
              S.uploads.delete(ca.action_id);
              S.failedAction = null;
              S.uploadNote = "";
              upload(ca);
            },
          },
          "Retry upload"
        )
      );
    }
    const key = JSON.stringify([v.datasets, ca, S.uploadNote, Boolean(S.failedAction)]);
    if (S.keys.files === key) return;
    S.keys.files = key;
    S.N.files.replaceChildren(...kids);
  }

  async function upload(ca) {
    if (S.uploads.has(ca.action_id)) return;
    S.uploads.add(ca.action_id);
    const sid = S.sid;
    try {
      const t = await api.get(`/agent/sessions/${sid}/client-action`);
      if (!t || t.action_id !== ca.action_id) {
        S.uploads.delete(ca.action_id);
        return;
      }
      const file = S.files.get(fileKey(t.file_name, t.sha256));
      if (!file) {
        // Parked: the page no longer holds the file (for example after a reload).
        S.missing = { action_id: t.action_id, key: fileKey(t.file_name, t.sha256), name: t.file_name };
        S.uploadNote = `Pick ${t.file_name} again above to upload it.`;
        renderFiles(S.view);
        return;
      }
      if (file.size !== t.size_bytes) throw new Error(`${t.file_name} changed size since it was shared; share it again.`);
      S.uploadNote = `Uploading ${t.file_name}…`;
      renderFiles(S.view);
      let res;
      try {
        res = await fetch(t.upload_url, { method: t.method || "PUT", headers: { ...(t.headers || {}) }, body: file });
      } catch (err) {
        throw new Error(`Upload of ${t.file_name} failed. The bucket may not allow uploads from this page (CORS).`);
      }
      if (!res.ok) throw new Error(`Upload of ${t.file_name} failed (${res.status}).`);
      const v = await api.post(`/agent/sessions/${sid}/client-action/${t.action_id}/complete`);
      S.uploadNote = `Uploaded ${t.file_name}.`;
      if (sid === S.sid && alive()) {
        apply(v);
        restart();
      }
      toast(`Uploaded ${t.file_name}`);
    } catch (err) {
      // Stays in S.uploads so polling does not retry it; the user retries explicitly.
      S.failedAction = ca;
      S.uploadNote = err.message;
      toast(err.message, true);
      if (S.view) renderFiles(S.view);
    }
  }

  // --- audit -----------------------------------------------------------------------------
  function loadAudit() {
    return attempt(async () => {
      const out = await api.get(`/agent/sessions/${S.sid}/audit`);
      const records = out.records || [];
      if (!records.length) return S.N.audit.replaceChildren(el("p", { class: "empty" }, "No audit records."));
      S.N.audit.replaceChildren(
        el(
          "div",
          { class: "as-scroll" },
          el(
            "table",
            {},
            el("thead", {}, el("tr", {}, ...["Seq", "At", "Event", "Actor", "Tool", "Decision", "Result"].map((h) => el("th", {}, h)))),
            el(
              "tbody",
              {},
              ...records.map((r) =>
                el("tr", {}, el("td", { class: "num" }, cell(r.seq)), el("td", { class: "id" }, r.at), el("td", {}, r.event_type), el("td", {}, r.decided_by || r.actor), el("td", {}, r.tool || "—"), el("td", {}, r.decision || "—"), el("td", {}, r.result_status))
              )
            )
          )
        )
      );
    });
  }

  mountRail();
})();
