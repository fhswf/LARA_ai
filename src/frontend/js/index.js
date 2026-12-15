document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("loginForm");
  const usernameInput = document.getElementById("username");
  const passwordInput = document.getElementById("password");
  const errorMsg = document.getElementById("errorMsg");

  // Real REST API call: POST /api/auth/login (OAuth2 password form)
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorMsg.style.display = "none";

    const body = new URLSearchParams({
      username: usernameInput.value.trim(),
      password: passwordInput.value
    });

    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body
      });
      if (!response.ok) {
        throw new Error("Benutzername oder Passwort falsch.");
      }
      const data = await response.json();
      sessionStorage.setItem("lecturer_token", data.access_token);
      sessionStorage.setItem("lecturer_name", body.get("username"));
      window.location.href = "dashboard.html";
    } catch (err) {
      errorMsg.textContent = err.message || "Login fehlgeschlagen.";
      errorMsg.style.display = "block";
    }
  });
});