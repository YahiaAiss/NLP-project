/* Dar Al-Kotob NLP — Shared client utilities */

document.addEventListener("DOMContentLoaded", () => {
  // Mobile nav toggle
  const toggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (toggle && navLinks) {
    toggle.addEventListener("click", () => {
      navLinks.classList.toggle("open");
    });
  }

  // Lightbox for matplotlib figures
  const lightbox = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightboxImg");
  const lbTitle = document.getElementById("lightboxTitle");
  const lbClose = document.getElementById("lightboxClose");

  if (lightbox && lbImg && lbTitle) {
    document.querySelectorAll("[data-lightbox-src]").forEach((el) => {
      el.addEventListener("click", () => {
        lbImg.src = el.getAttribute("data-lightbox-src");
        lbTitle.textContent = el.getAttribute("data-lightbox-title") || "Figure";
        lightbox.classList.add("open");
      });
    });

    const closeLb = () => {
      lightbox.classList.remove("open");
      lbImg.src = "";
    };

    if (lbClose) lbClose.addEventListener("click", closeLb);
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLb();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && lightbox.classList.contains("open")) closeLb();
    });
  }
});

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatNumber(n) {
  return Number(n || 0).toLocaleString("fr-FR");
}
