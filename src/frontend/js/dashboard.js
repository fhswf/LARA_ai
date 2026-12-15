document.addEventListener("DOMContentLoaded", () => {
  const inactiveState = document.getElementById("inactiveState");
  const activeState = document.getElementById("activeState");
  const startSessionBtn = document.getElementById("startSessionBtn");
  const endSessionBtn = document.getElementById("endSessionBtn");
  const sessionIdDisplay = document.getElementById("sessionIdDisplay");
  const joinLink = document.getElementById("joinLink");
  const qrcodeContainer = document.getElementById("qrcode");
  const feedLists = {
    comments: document.getElementById("feedComments"),
    questions: document.getElementById("feedQuestions")
  };
  const feedCounts = {
    comments: document.getElementById("tabCountComments"),
    questions: document.getElementById("tabCountQuestions"),
    spam: document.getElementById("tabCountSpam")
  };
  const feedSpam = document.getElementById("feedSpam");
  const emptyLabels = {
    comments: "Noch keine Kommentare",
    questions: "Noch keine Fragen",
    spam: "Kein Spam"
  };
  const logoutBtn = document.getElementById("logoutBtn");
  const logoutBtnActive = document.getElementById("logoutBtnActive");
  const tabBar = document.getElementById("tabBar");
  const tabButtons = tabBar.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");

  let qrCodeObj = null;
  let currentSession = null;
  let messages = [];
  let spamMessages = [];
  let spamDetails = null;
  let clusterCards = new Map();
  let es = null;

  // Real REST POST /api/sessions (lecturer JWT required)
  function getToken() {
    return sessionStorage.getItem("lecturer_token");
  }

  function authHeaders() {
    const token = getToken();
    return token ? { Authorization: "Bearer " + token } : {};
  }

  function redirectToLogin() {
    sessionStorage.removeItem("lecturer_token");
    window.location.href = "index.html";
  }

  async function createSession() {
    const response = await fetch("/api/sessions", { method: "POST", headers: authHeaders() });
    if (response.status === 401) {
      redirectToLogin();
      throw new Error("Sitzung ist abgelaufen, bitte erneut anmelden.");
    }
    if (!response.ok) {
      throw new Error(`POST /api/sessions failed: ${response.status}`);
    }
    return response.json();
  }

  // Real REST DELETE /api/sessions/{id} — hard-deletes all session data
  async function deleteSession(sessionId) {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      headers: authHeaders()
    });
    if (response.status === 401) {
      redirectToLogin();
      throw new Error("Sitzung ist abgelaufen, bitte erneut anmelden.");
    }
    if (!response.ok) {
      throw new Error(`DELETE /api/sessions/${sessionId} failed: ${response.status}`);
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

  function loadState() {
    if (!getToken()) {
      redirectToLogin();
      return;
    }
    const savedSession = safeJsonParse(localStorage.getItem("active_session"));
    if (savedSession && savedSession.session_id) {
      currentSession = savedSession;
      const storedMsgs = localStorage.getItem("messages_" + currentSession.session_id);
      messages = safeJsonParse(storedMsgs, []);
      const storedSpam = localStorage.getItem("spam_" + currentSession.session_id);
      spamMessages = safeJsonParse(storedSpam, []);
      renderActiveState();
    } else {
      renderInactiveState();
    }
  }

  function renderInactiveState() {
    inactiveState.style.display = "block";
    activeState.style.display = "none";
    currentSession = null;
    messages = [];
    spamMessages = [];
    spamDetails = null;
    clusterCards.forEach(card => card.remove());
    clusterCards.clear();
    disconnectStream();
  }

  function renderActiveState() {
    inactiveState.style.display = "none";
    activeState.style.display = "flex";
    
    sessionIdDisplay.textContent = currentSession.session_id;
    const url = window.location.origin + window.location.pathname.replace("dashboard.html", "s/") + currentSession.session_id;
    joinLink.href = url;
    joinLink.textContent = url;

    // Render QR Code
    qrcodeContainer.innerHTML = "";
    qrCodeObj = new QRCode(qrcodeContainer, {
      text: url,
      width: 160,
      height: 160
    });

    const savedTab = localStorage.getItem("dashboard_active_tab") || "sessionInfo";
    switchTab(savedTab);
    renderClusters([], []);
    renderSpam();
    connectStream();
  }

  // Native SSE Stream from backend (auto-reconnects on error).
  // EventSource cannot send headers, so the JWT travels as ?token=.
  function connectStream() {
    if (es) return;
    const token = getToken();
    if (!token) {
      redirectToLogin();
      return;
    }
    const url = `/api/sessions/${encodeURIComponent(currentSession.session_id)}/dashboard/stream?token=${encodeURIComponent(token)}`;
    es = new EventSource(url);
    es.addEventListener("dashboard_update", (event) => {
      let data;
      try {
        data = JSON.parse(event.data);
      } catch (e) {
        console.error("Fehler beim Parsen des dashboard_update-Events:", e);
        return;
      }
      handleDashboardUpdate(data);
    });
    es.onerror = () => {
      console.error("SSE-Verbindung unterbrochen — EventSource reconnectet automatisch.");
    };
  }

  function handleDashboardUpdate(data) {
    if (!currentSession || data.session_id !== currentSession.session_id) return;
    messages = (data.messages || []).map((m) => ({
      id: m.id,
      senderId: null,
      sessionId: m.session_id,
      text: m.text,
      timestamp: new Date().toISOString(),
      tag: m.type || "Kommentar",
      clusterId: m.cluster_id,
      addressed: Boolean(m.addressed)
    }));
    spamMessages = (data.spam || []).map((s) => ({
      id: s.id,
      senderId: null,
      sessionId: s.session_id,
      text: s.text,
      timestamp: new Date().toISOString(),
      tag: s.type || "Kommentar",
      isSpam: true
    }));
    localStorage.setItem("messages_" + currentSession.session_id, JSON.stringify(messages));
    localStorage.setItem("spam_" + currentSession.session_id, JSON.stringify(spamMessages));
    renderClusters(data.clusters || [], data.summaries || []);
    renderSpam();
  }

  function disconnectStream() {
    if (es) {
      es.close();
      es = null;
    }
  }

  function switchTab(tabId) {
    tabButtons.forEach(btn => {
      btn.classList.toggle("active", btn.dataset.tab === tabId);
    });
    tabPanels.forEach(panel => {
      panel.classList.toggle("active", panel.id === "panel" + tabId.charAt(0).toUpperCase() + tabId.slice(1));
    });
    localStorage.setItem("dashboard_active_tab", tabId);
  }

  function tagToColumn(tag) {
    if (tag === "Frage") return "questions";
    return "comments";
  }

  function feedItemHtml(msg) {
    return `
      <div class="feed-item">
        <span class="feed-text">${escapeHtml(msg.text)}</span>
        <div class="feed-time">${new Date(msg.timestamp).toLocaleTimeString()}</div>
      </div>
    `;
  }

  function memberItemHtml(m) {
    return `
      <div class="feed-item message-item${m.addressed ? " addressed" : ""}">
        <label class="message-addressed-label">
          <input
            type="checkbox"
            class="message-addressed"
            data-message-id="${m.id}"
            ${m.addressed ? "checked" : ""}
            aria-label="Nachricht als besprochen markieren"
          >
        </label>
        <span class="feed-text">${escapeHtml(m.text)}</span>
        <div class="feed-time">${new Date(m.timestamp).toLocaleTimeString()}</div>
      </div>
    `;
  }

  function buildClusterCard() {
    const card = document.createElement("div");
    card.className = "feed-item cluster-card";
    const text = document.createElement("span");
    text.className = "feed-text";
    const details = document.createElement("details");
    details.appendChild(document.createElement("summary"));
    const members = document.createElement("div");
    members.className = "feed-col-list";
    details.appendChild(members);
    card.append(text, details);
    return card;
  }

  function updateClusterCard(card, cluster, members, summaries) {
    const summary = (summaries || []).find((s) => s.cluster_id === cluster.id);
    card.querySelector(".feed-text").innerHTML = summary
      ? formatSummaryHtml(summary.text)
      : "";
    const count = members.length || cluster.message_count || 0;
    const details = card.querySelector("details");
    details.querySelector("summary").textContent =
      count === 1 ? "Zeige 1 Nachricht" : `Zeige ${count} Nachrichten`;
    const membersDiv = details.querySelector(".feed-col-list");
    membersDiv.innerHTML = members.length === 0
      ? `<p><small>Keine Nachrichten</small></p>`
      : members.map(memberItemHtml).join("");
  }

  // Cluster cards in Fragen/Kommentare: card DOM is created once per stable cluster
  // key (the smallest member message id — cluster ids in the DB are regenerated each
  // batch, so they are not stable). Retaining the card across snapshots preserves the
  // native <details> open state while summaries/counts/members update in place.
  function renderClusters(clusters, summaries) {
    const wanted = clusters || [];

    const membersByClusterId = new Map();
    messages.forEach(m => {
      if (m.clusterId == null) return;
      if (!membersByClusterId.has(m.clusterId)) membersByClusterId.set(m.clusterId, []);
      membersByClusterId.get(m.clusterId).push(m);
    });

    const buckets = { comments: [], questions: [] };
    const keyByClusterId = new Map();
    wanted.forEach(c => {
      const members = membersByClusterId.get(c.id) || [];
      const key = members.length
        ? String(Math.min(...members.map(m => Number(m.id))))
        : "cluster-" + c.id;
      keyByClusterId.set(c.id, key);
      buckets[tagToColumn(c.type)].push({ cluster: c, key });
    });

    clusterCards.forEach((card, key) => {
      if (![...keyByClusterId.values()].includes(key)) {
        card.remove();
        clusterCards.delete(key);
      }
    });

    Object.keys(buckets).forEach(col => {
      const list = buckets[col];
      feedCounts[col].textContent = list.length;
      const container = feedLists[col];
      if (list.length === 0) {
        container.innerHTML = `<p><small>${emptyLabels[col]}</small></p>`;
        return;
      }
      container.innerHTML = "";
      list.forEach(({ cluster, key }) => {
        let card = clusterCards.get(key);
        if (!card) {
          card = buildClusterCard();
          clusterCards.set(key, card);
        }
        updateClusterCard(card, cluster, membersByClusterId.get(cluster.id) || [], summaries);
        container.appendChild(card);
      });
    });
  }

  // Spam row: native <details>/<summary>, counter in summary, content hidden until expanded.
  function renderSpam() {
    feedCounts.spam.textContent = spamMessages.length;
    if (!spamDetails) {
      spamDetails = document.createElement("details");
      spamDetails.id = "spamDetails";
      spamDetails.appendChild(document.createElement("summary"));
      const content = document.createElement("div");
      content.className = "feed-col-list";
      content.id = "spamDetailsContent";
      spamDetails.appendChild(content);
      feedSpam.innerHTML = "";
      feedSpam.appendChild(spamDetails);
    }
    spamDetails.querySelector("summary").textContent =
      `${spamMessages.length} gefilterte Nachrichten (Klicken zum Aufklappen)`;
    const content = spamDetails.querySelector("#spamDetailsContent");
    content.innerHTML = spamMessages.length === 0
      ? `<p><small>${emptyLabels.spam}</small></p>`
      : spamMessages.map(feedItemHtml).join("");
  }

  function escapeHtml(str) {
    return str.replace(/[&<>'"]/g, 
      tag => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[tag] || tag)
    );
  }

  function formatSummaryHtml(text) {
    return escapeHtml(String(text ?? "")).replace(
      /\*\*([^*]+)\*\*/g,
      "<strong>$1</strong>"
    );
  }

  startSessionBtn.addEventListener("click", async () => {
    try {
      const session = await createSession();
      currentSession = session;
      localStorage.setItem("active_session", JSON.stringify(session));
      renderActiveState();
    } catch (err) {
      console.error("Fehler beim Starten der Session:", err);
      alert("Fehler beim Starten der Session.");
    }
  });

  endSessionBtn.addEventListener("click", async () => {
    if (!currentSession) return;
    if (confirm("Möchten Sie diese Session wirklich beenden und alle Daten löschen?")) {
      try {
        const sessionId = currentSession.session_id;
        await deleteSession(sessionId);
        localStorage.removeItem("active_session");
        localStorage.removeItem("messages_" + sessionId);
        localStorage.removeItem("spam_" + sessionId);
        renderInactiveState();
        alert("Session " + sessionId + " wurde erfolgreich gelöscht.");
      } catch (err) {
        console.error("Fehler beim Beenden der Session:", err);
        alert("Fehler beim Beenden der Session.");
      }
    }
  });

  function logout() {
    sessionStorage.removeItem("lecturer_token");
    window.location.href = "index.html";
  }

  logoutBtn.addEventListener("click", logout);
  logoutBtnActive.addEventListener("click", logout);

  tabButtons.forEach(btn => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.addEventListener("change", async (event) => {
    const checkbox = event.target.closest(".message-addressed");
    if (!checkbox || !currentSession) return;

    const messageId = Number(checkbox.dataset.messageId);
    const requested = checkbox.checked;
    const item = checkbox.closest(".message-item");
    checkbox.disabled = true;
    try {
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(currentSession.session_id)}/messages/${messageId}/addressed`,
        {
          method: "PATCH",
          headers: { ...authHeaders(), "Content-Type": "application/json" },
          body: JSON.stringify({ addressed: requested })
        }
      );
      if (response.status === 401) {
        redirectToLogin();
        return;
      }
      if (!response.ok) {
        throw new Error(`PATCH addressed failed: ${response.status}`);
      }
      const data = await response.json();
      messages = messages.map((m) =>
        m.id === messageId ? { ...m, addressed: Boolean(data.addressed) } : m
      );
      localStorage.setItem(
        "messages_" + currentSession.session_id,
        JSON.stringify(messages)
      );
      if (item) item.classList.toggle("addressed", Boolean(data.addressed));
    } catch (err) {
      checkbox.checked = !requested;
      console.error("Fehler beim Markieren der Nachricht:", err);
      alert("Nachricht konnte nicht markiert werden.");
    } finally {
      checkbox.disabled = false;
    }
  });

  loadState();
});
