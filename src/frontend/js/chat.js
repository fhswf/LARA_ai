document.addEventListener("DOMContentLoaded", () => {
  const urlParams = new URLSearchParams(window.location.search);
  let sessionId = urlParams.get("session");
  if (!sessionId) {
    const pathMatch = window.location.pathname.match(/^\/s\/([^/]+)\/?$/);
    if (pathMatch) sessionId = decodeURIComponent(pathMatch[1]);
  }

  let clientId = sessionStorage.getItem("feedback_client_id");
  if (!clientId) {
    clientId = "c_" + Math.random().toString(36).substr(2, 9);
    sessionStorage.setItem("feedback_client_id", clientId);
  }

  // Anonymous per-device identity for vote deduplication (F15). Stored in
  // localStorage so a reload keeps the same token and cannot double-vote.
  let clientToken = localStorage.getItem("client_token");
  if (!clientToken) {
    clientToken = (typeof crypto !== "undefined" && crypto.randomUUID)
      ? crypto.randomUUID()
      : "tok_" + Math.random().toString(36).substr(2, 9) + Date.now().toString(36);
    localStorage.setItem("client_token", clientToken);
  }

  const sessionInfo = document.getElementById("sessionInfo");
  const invalidSessionAlert = document.getElementById("invalidSessionAlert");
  const chatInterface = document.getElementById("chatInterface");
  const messageForm = document.getElementById("messageForm");
  const sendBtn = document.getElementById("sendBtn");
  const spamWarning = document.getElementById("spam-warning");
  const messageInput = document.getElementById("messageInput");
  const messageStream = document.getElementById("messageStream");
  const aiInfoDialog = document.getElementById("aiInfoDialog");
  const aiInfoConfirm = document.getElementById("aiInfoConfirm");

  let messages = [];
  let es = null;
  let spamTimer = null;

  // Messages this device has already upvoted (dedup + disabled buttons).
  // Keys are JSON object property names (strings) so the Set stays sparse-safe.
  let votedIds = new Set(safeJsonParse(localStorage.getItem("voted_" + sessionId), []));
  // Live official upvote counts per message id, seeded from SSR and kept in
  // sync by the vote_sync SSE event.
  let upvoteCounts = new Map();

  // POST /api/sessions/{session_id}/messages
  async function postMessage(text) {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    if (!response.ok) {
      const err = new Error(`POST /api/sessions/${sessionId}/messages failed: ${response.status}`);
      err.status = response.status;
      throw err;
    }
    return response.json();
  }

  function safeJsonParse(str, fallback = null) {
    if (!str) return fallback;
    try {
      return JSON.parse(str);
    } catch (e) {
      console.error("Error parsing JSON from localStorage:", e);
      return fallback;
    }
  }

  function init() {
    if (!sessionId) {
      showError("Keine Session-ID in URL angegeben.");
      return;
    }

    sessionInfo.innerHTML = `Verbunden mit Session: <strong>${escapeHtml(sessionId)}</strong> (Anonym)`;
    invalidSessionAlert.style.display = "none";

    const consented = sessionStorage.getItem("ai_consent_" + sessionId);
    if (consented) {
      chatInterface.style.display = "block";
      loadMessages();
      setupSSEStream();
    } else {
      aiInfoDialog.showModal();
    }
  }

  aiInfoConfirm.addEventListener("click", () => {
    sessionStorage.setItem("ai_consent_" + sessionId, "1");
    aiInfoDialog.close();
    chatInterface.style.display = "block";
    loadMessages();
    setupSSEStream();
  });

  aiInfoDialog.addEventListener("cancel", (e) => {
    e.preventDefault();
  });

  function showError(msg) {
    sessionInfo.textContent = msg;
    invalidSessionAlert.style.display = "block";
    chatInterface.style.display = "none";
  }

  function formatTime(date) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  // Server-rendered history bubbles carry a raw UTC ISO timestamp in
  // data-timestamp; render it in the client's local timezone.
  function hydrateTimestamps() {
    messageStream.querySelectorAll("[data-timestamp]").forEach((el) => {
      const d = new Date(el.dataset.timestamp);
      if (isNaN(d.getTime())) return;
      el.textContent = formatTime(d);
    });
  }

  function loadMessages() {
    hydrateTimestamps();
    const storedMsgs = localStorage.getItem("messages_" + sessionId);
    if (storedMsgs) {
      messages = safeJsonParse(storedMsgs, []);
      renderMessages();
      syncVoteButtonStates();
      return;
    }
    const seeded = seedFromServerDom();
    if (seeded.length > 0) {
      messages = seeded;
      syncVoteButtonStates();
      return;
    }
    messages = [];
    renderMessages();
  }

  // Cold start: the server already rendered the history into the DOM. Seed the
  // in-memory list from those bubbles (newest-first, matching the storage
  // convention) and keep the server-rendered markup so true creation times
  // survive, instead of wiping #messageStream with an empty state.
  function seedFromServerDom() {
    const nodes = Array.from(messageStream.querySelectorAll('[id^="msg-"]'));
    return nodes.reverse().map(node => {
      const meta = node.querySelector(".bubble-meta");
      const iso = meta ? meta.dataset.timestamp : "";
      const parsed = iso ? new Date(iso) : null;
      const btn = node.querySelector(".vote-btn");
      const upvotes = btn ? Number(btn.dataset.upvotes) || 0 : 0;
      const id = Number(node.id.slice(4));
      upvoteCounts.set(id, upvotes);
      return {
        id: id,
        senderId: null,
        sessionId: sessionId,
        text: node.firstElementChild ? node.firstElementChild.textContent : "",
        timestamp: parsed && !isNaN(parsed.getTime()) ? parsed.toISOString() : new Date().toISOString(),
        upvotes: upvotes,
        tag: "Kommentar"
      };
    });
  }

  // Storage layout is newest-first (dashboard uses unshift), chat renders chronologically
  function renderMessages() {
    if (messages.length === 0) {
      messageStream.innerHTML = "<p class=\"empty\">Noch keine Nachrichten vorhanden.</p>";
      return;
    }

    messageStream.innerHTML = messages.slice().reverse().map(bubbleHtml).join("");
    messageStream.scrollTop = messageStream.scrollHeight;
  }

  function bubbleHtml(msg) {
    const own = msg.senderId && msg.senderId === clientId;
    const bubbleClass = own ? "bubble bubble-own" : "bubble bubble-in";
    const idAttr = msg.id ? ` id="msg-${msg.id}"` : "";
    const upvotes = upvoteCounts.get(msg.id) ?? msg.upvotes ?? 0;
    const voted = votedIds.has(msg.id);
    const voteBtn = own ? "" : `
      <button type="button" class="vote-btn" data-vote-id="${msg.id}" data-upvotes="${upvotes}" aria-pressed="${voted}" ${voted ? "disabled" : ""}>
        ▲ <span class="vote-count">${upvotes}</span>
      </button>`;
    return `
      <div${idAttr} class="${bubbleClass}">
        <div>${escapeHtml(msg.text)}</div>
        <div class="bubble-meta">${voteBtn}${formatTime(new Date(msg.timestamp))}</div>
      </div>
    `;
  }

  function escapeHtml(str) {
    return str.replace(/[&<>'"]/g,
      tag => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[tag] || tag)
    );
  }

  // Optimistic upvote UI: increment + disable instantly, roll back on failure,
  // then converge to the official server state via vote_sync.
  function syncVoteButtonStates() {
    messageStream.querySelectorAll(".vote-btn").forEach((btn) => {
      const id = Number(btn.dataset.voteId);
      if (votedIds.has(id)) {
        btn.disabled = true;
        btn.classList.add("voted");
        btn.setAttribute("aria-pressed", "true");
      }
    });
  }

  function applyUpvotes(upvotesByMessageId) {
    Object.entries(upvotesByMessageId || {}).forEach(([id, count]) => {
      const messageId = Number(id);
      upvoteCounts.set(messageId, count);
      const countEl = document.querySelector(`#msg-${messageId} .vote-count`);
      if (countEl) countEl.textContent = String(count);
    });
  }

  messageStream.addEventListener("click", async (e) => {
    const btn = e.target.closest(".vote-btn");
    if (!btn || btn.disabled || !sessionId) return;

    const messageId = Number(btn.dataset.voteId);
    if (votedIds.has(messageId)) return;

    const countEl = btn.querySelector(".vote-count");
    const previous = Number(countEl ? countEl.textContent : 0) || 0;

    // Optimistic update: show the vote instantly.
    votedIds.add(messageId);
    upvoteCounts.set(messageId, previous + 1);
    if (countEl) countEl.textContent = String(previous + 1);
    btn.disabled = true;
    btn.classList.add("voted");
    btn.setAttribute("aria-pressed", "true");

    try {
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}/messages/${messageId}/vote`,
        {
          method: "POST",
          headers: { "X-Client-Token": clientToken }
        }
      );
      if (!response.ok) {
        const err = new Error(`Vote POST failed: ${response.status}`);
        err.status = response.status;
        throw err;
      }
      localStorage.setItem("voted_" + sessionId, JSON.stringify([...votedIds]));
    } catch (err) {
      // Roll back the optimistic state on failure.
      votedIds.delete(messageId);
      upvoteCounts.set(messageId, previous);
      if (countEl) countEl.textContent = String(previous);
      btn.disabled = false;
      btn.classList.remove("voted");
      btn.setAttribute("aria-pressed", "false");
      if (err.status === 404 || err.status === 410) {
        console.error("Vote abgelehnt (Session beendet oder Nachricht entfernt):", err.status);
      } else {
        console.error("Fehler beim Upvoten:", err);
      }
    }
  });

  messageForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = messageInput.value.trim();
    if (!text) return;

    messageInput.disabled = true;
    try {
      const data = await postMessage(text);
      messages.unshift({
        id: data.id,
        senderId: clientId,
        sessionId: sessionId,
        text: data.text,
        timestamp: new Date().toISOString(),
        upvotes: 0,
        tag: "Kommentar"
      });
      localStorage.setItem("messages_" + sessionId, JSON.stringify(messages));
      renderMessages();
      messageInput.value = "";
      messageInput.placeholder = "Stellen Sie eine Frage oder geben Sie Feedback...";
    } catch (err) {
      if (err.status === 400) {
        messageInput.setAttribute("aria-invalid", "true");
        spamWarning.style.display = "block";
        clearTimeout(spamTimer);
        spamTimer = setTimeout(() => {
          messageInput.removeAttribute("aria-invalid");
          spamWarning.style.display = "none";
        }, 3000);
      } else if (err.status === 404 || err.status === 410) {
        if (es) { es.close(); es = null; }
        showError("Die Session wurde beendet oder existiert nicht.");
      } else {
        console.error("Fehler beim Senden der Nachricht:", err);
      }
    } finally {
      messageInput.disabled = false;
      messageInput.focus();
    }
  });

  // Native SSE Stream from backend (auto-reconnects on error)
  function setupSSEStream() {
    if (es) return;
    es = new EventSource(`/api/sessions/${encodeURIComponent(sessionId)}/stream`);
    es.addEventListener("session_ended", () => {
      es.close();
      es = null;
      showError("Die Session wurde beendet. Es können keine weiteren Nachrichten gesendet werden.");
    });
    es.addEventListener("vote_sync", (event) => {
      let data;
      try {
        data = JSON.parse(event.data);
      } catch (e) {
        console.error("Fehler beim Parsen des vote_sync-Events:", e);
        return;
      }
      if (data.session_id !== sessionId) return;
      applyUpvotes(data.upvotes);
    });
    es.onmessage = (event) => {
      let data;
      try {
        data = JSON.parse(event.data);
      } catch (e) {
        console.error("Fehler beim Parsen des SSE-Events:", e);
        return;
      }
      if (data.session_id !== sessionId) return;
      if (document.getElementById("msg-" + data.id)) return;
      if (messages.some((m) => m.id === data.id)) return;
      messages.unshift({
        id: data.id,
        senderId: null,
        sessionId: data.session_id,
        text: data.text,
        timestamp: new Date().toISOString(),
        upvotes: 0,
        tag: data.type || "Kommentar"
      });
      localStorage.setItem("messages_" + sessionId, JSON.stringify(messages));
      renderMessages();
    };
    es.onerror = () => {
      console.error("SSE-Verbindung unterbrochen — EventSource reconnectet automatisch.");
    };
  }

  init();
});
