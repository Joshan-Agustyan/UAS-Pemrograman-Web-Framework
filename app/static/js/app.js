/* BookWise - shared behaviour: API helper, toasts, star ratings, cover fallback, mobile nav. */
(function () {
  "use strict";
  var BW = (window.BookWise = {});
  var SVG_NS = "http://www.w3.org/2000/svg";

  BW.api = function (url, options) {
    var opts = Object.assign({ credentials: "same-origin", headers: { "Content-Type": "application/json", Accept: "application/json" } }, options || {});
    return fetch(url, opts).then(function (res) {
      return res.json().catch(function () { return null; }).then(function (data) {
        if (!res.ok) {
          var detail = data && data.detail;
          var message = (detail && detail.message) || (typeof detail === "string" ? detail : "") || "Something went wrong. Please try again.";
          var err = new Error(message);
          err.status = res.status;
          throw err;
        }
        return data;
      });
    });
  };

  BW.toast = function (message, kind) {
    var region = document.getElementById("toast-region");
    if (!region) return;
    var el = document.createElement("div");
    el.className = "toast" + (kind === "error" ? " toast--error" : "");
    el.textContent = message;
    region.appendChild(el);
    setTimeout(function () { el.remove(); }, 3200);
  };

  function icon(name) {
    var svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    var use = document.createElementNS(SVG_NS, "use");
    use.setAttribute("href", "#i-" + name);
    svg.appendChild(use);
    return svg;
  }
  BW.icon = icon;

  BW.setStars = function (container, value) {
    container.dataset.value = String(value);
    container.querySelectorAll(".star").forEach(function (btn) {
      var n = Number(btn.dataset.rating);
      btn.classList.toggle("is-on", n <= value);
      btn.setAttribute("aria-pressed", n === value ? "true" : "false");
    });
  };

  BW.makeStars = function (bookId, value) {
    var wrap = document.createElement("div");
    wrap.className = "stars";
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", "Your rating");
    wrap.dataset.stars = "";
    wrap.dataset.bookId = String(bookId);
    for (var n = 1; n <= 5; n++) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "star";
      btn.dataset.rating = String(n);
      btn.setAttribute("aria-label", n + " of 5 stars");
      btn.appendChild(icon("star"));
      wrap.appendChild(btn);
    }
    BW.setStars(wrap, value || 0);
    return wrap;
  };

  /* Cover with a typographic fallback underneath, so a broken image never leaves a blank box. */
  BW.hasCover = function (url) { return !!url && url.indexOf("nophoto") === -1; };
  BW.makeCover = function (book, size) {
    var el = document.createElement("div");
    el.className = "cover cover--" + (size || "sm") + " tone-" + (book.id % 4);
    var type = document.createElement("div");
    type.className = "cover__type";
    var t = document.createElement("span");
    t.className = "cover__title";
    t.textContent = book.title;
    var a = document.createElement("span");
    a.className = "cover__author";
    a.textContent = (book.authors || "").split(",")[0];
    type.appendChild(t);
    type.appendChild(a);
    if (BW.hasCover(book.image_url)) {
      type.setAttribute("aria-hidden", "true");
      var img = document.createElement("img");
      img.className = "cover__img";
      img.alt = "Cover of " + book.title;
      img.loading = "lazy";
      img.referrerPolicy = "no-referrer";
      img.src = book.image_url;
      el.appendChild(img);
    }
    el.appendChild(type);
    return el;
  };

  // Remove images that fail to load so the typographic cover shows through.
  document.addEventListener("error", function (e) {
    var t = e.target;
    if (t && t.tagName === "IMG" && t.classList.contains("cover__img")) {
      var type = t.parentNode.querySelector(".cover__type");
      if (type) type.removeAttribute("aria-hidden");
      t.remove();
    }
  }, true);

  // Star rating (works for server-rendered and script-built widgets).
  document.addEventListener("click", function (e) {
    var btn = e.target.closest(".star");
    if (!btn) return;
    var wrap = btn.closest("[data-stars]");
    if (!wrap || !wrap.dataset.bookId) return;
    var value = Number(btn.dataset.rating);
    if (Number(wrap.dataset.value) === value || wrap.dataset.busy === "true") return;
    var previous = Number(wrap.dataset.value || 0);
    wrap.dataset.busy = "true";
    BW.setStars(wrap, value);
    BW.api("/api/ratings/" + wrap.dataset.bookId, { method: "PUT", body: JSON.stringify({ rating: value }) })
      .then(function (saved) {
        BW.toast("Saved " + value + " of 5 for \u201c" + saved.book.title + "\u201d");
        document.dispatchEvent(new CustomEvent("bw:rating-saved", { detail: saved }));
      })
      .catch(function (err) {
        BW.setStars(wrap, previous);
        BW.toast(err.message, "error");
      })
      .then(function () { delete wrap.dataset.busy; });
  });

  // Mobile navigation.
  var toggle = document.getElementById("nav-toggle");
  var nav = document.getElementById("site-nav");
  if (toggle && nav) {
    toggle.addEventListener("click", function () {
      var open = nav.classList.toggle("is-open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // Confirm destructive form submits.
  document.addEventListener("submit", function (e) {
    var msg = e.target.getAttribute("data-confirm");
    if (msg && !window.confirm(msg)) e.preventDefault();
  });
})();
