/* Book picker used on Recommendations and My Ratings: search, rate with stars, manage the shelf. */
(function () {
  "use strict";
  var BW = window.BookWise;
  var shelfList = document.getElementById("shelf-list");
  if (!BW || !shelfList) return;

  var searchInput = document.getElementById("search-input");
  var resultsList = document.getElementById("search-results");
  var countEl = document.getElementById("shelf-count");
  var emptyEl = document.getElementById("shelf-empty");
  var barEl = document.getElementById("shelf-bar");
  var needEl = document.getElementById("shelf-need");
  var goBtn = document.getElementById("recommend-btn");
  var topN = document.getElementById("top-n");
  var messageEl = document.getElementById("picker-message");
  var avgEl = document.getElementById("shelf-average");
  var minRatings = Number(shelfList.dataset.min || 0);

  var shelf = new Map();   // book id -> { book, rating }

  function showMessage(text) {
    if (!messageEl) return;
    messageEl.textContent = text || "";
    messageEl.hidden = !text;
  }

  function renderShelf() {
    shelfList.textContent = "";
    var items = Array.from(shelf.values());
    items.forEach(function (entry) {
      var li = document.createElement("li");
      li.className = "shelf-item";
      li.appendChild(BW.makeCover(entry.book, "sm"));

      var info = document.createElement("div");
      var title = document.createElement("p");
      title.className = "result__title";
      title.textContent = entry.book.title;
      var author = document.createElement("p");
      author.className = "result__author";
      author.textContent = (entry.book.authors || "").split(",")[0];
      info.appendChild(title);
      info.appendChild(author);
      li.appendChild(info);

      var side = document.createElement("div");
      side.className = "shelf-item__side";
      side.appendChild(BW.makeStars(entry.book.id, entry.rating));
      var remove = document.createElement("button");
      remove.type = "button";
      remove.className = "link-btn";
      remove.textContent = "Remove";
      remove.setAttribute("aria-label", "Remove " + entry.book.title + " from your ratings");
      remove.addEventListener("click", function () { removeBook(entry.book.id); });
      side.appendChild(remove);
      li.appendChild(side);
      shelfList.appendChild(li);
    });

    var n = items.length;
    if (countEl) countEl.textContent = String(n);
    if (emptyEl) emptyEl.hidden = n > 0;
    if (avgEl) {
      avgEl.textContent = n ? (items.reduce(function (s, e) { return s + e.rating; }, 0) / n).toFixed(1) : "-";
    }
    if (minRatings && barEl) {
      barEl.style.width = Math.min(100, (n / minRatings) * 100) + "%";
      var left = Math.max(0, minRatings - n);
      if (needEl) needEl.textContent = left > 0 ? "Rate " + left + " more " + (left === 1 ? "book" : "books") + " to unlock recommendations." : "You can get recommendations now.";
    }
    if (goBtn) goBtn.disabled = n < minRatings;
  }

  function removeBook(id) {
    BW.api("/api/ratings/" + id, { method: "DELETE" })
      .then(function () {
        shelf.delete(id);
        renderShelf();
        if (resultsList) {
          var stars = resultsList.querySelector('[data-book-id="' + id + '"]');
          if (stars) BW.setStars(stars, 0);
        }
      })
      .catch(function (err) { BW.toast(err.message, "error"); });
  }

  document.addEventListener("bw:rating-saved", function (e) {
    var saved = e.detail;
    var wasPresent = shelf.has(saved.book.id);
    shelf.set(saved.book.id, { book: saved.book, rating: saved.rating });
    if (!wasPresent) {
      // move the newest rating to the top of the shelf
      var entries = Array.from(shelf.entries());
      var last = entries.pop();
      shelf = new Map([last].concat(entries));
    }
    renderShelf();
    if (resultsList) {
      var stars = resultsList.querySelector('[data-book-id="' + saved.book.id + '"]');
      if (stars) BW.setStars(stars, saved.rating);
    }
  });

  function renderResults(books) {
    resultsList.textContent = "";
    if (!books.length) {
      var none = document.createElement("li");
      none.className = "empty";
      none.textContent = "No books match that search. Try a different title or author.";
      resultsList.appendChild(none);
      return;
    }
    books.forEach(function (book) {
      var li = document.createElement("li");
      li.className = "result";
      li.appendChild(BW.makeCover(book, "sm"));
      var info = document.createElement("div");
      var title = document.createElement("p");
      title.className = "result__title";
      title.textContent = book.title;
      var author = document.createElement("p");
      author.className = "result__author";
      author.textContent = (book.authors || "").split(",")[0];
      info.appendChild(title);
      info.appendChild(author);
      li.appendChild(info);
      var mine = shelf.get(book.id);
      li.appendChild(BW.makeStars(book.id, mine ? mine.rating : 0));
      resultsList.appendChild(li);
    });
  }

  var timer = null;
  var latest = 0;
  if (searchInput && resultsList) {
    searchInput.addEventListener("input", function () {
      clearTimeout(timer);
      var q = searchInput.value.trim();
      if (q.length < 2) { resultsList.textContent = ""; return; }
      timer = setTimeout(function () {
        var ticket = ++latest;
        BW.api("/api/books/search?q=" + encodeURIComponent(q) + "&limit=8")
          .then(function (data) { if (ticket === latest) renderResults(data.books); })
          .catch(function (err) { BW.toast(err.message, "error"); });
      }, 250);
    });
  }

  if (goBtn) {
    goBtn.addEventListener("click", function () {
      showMessage("");
      goBtn.disabled = true;
      goBtn.textContent = "Reading your taste...";
      BW.api("/api/recommendations", { method: "POST", body: JSON.stringify({ top_n: Number(topN ? topN.value : 10) }) })
        .then(function (data) { window.location.href = data.redirect_url; })
        .catch(function (err) {
          showMessage(err.message);
          goBtn.textContent = "Get recommendations";
          goBtn.disabled = shelf.size < minRatings;
        });
    });
  }

  BW.api("/api/ratings")
    .then(function (data) {
      data.ratings.forEach(function (r) { shelf.set(r.book.id, { book: r.book, rating: r.rating }); });
      renderShelf();
    })
    .catch(function (err) { showMessage(err.message); renderShelf(); });
})();
