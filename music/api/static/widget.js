/*! Sonora embeddable recommendations widget (no dependencies).
 *
 * <div data-sonora data-seeds="TRUFEXI12903CA6BB1" data-count="5" data-tenant="demo-radio"></div>
 * <script src="https://YOUR-API/widget.js" data-api="https://YOUR-API" async></script>
 *
 * The page's origin must be listed in MUSIC_CORS_ORIGINS on the API.
 */
(function () {
  var script = document.currentScript;
  var api = ((script && script.getAttribute("data-api")) || "").replace(/\/$/, "");
  if (!api && script) api = new URL(script.src).origin;

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    for (var k in attrs || {}) node.setAttribute(k, attrs[k]);
    if (text != null) node.textContent = text; // textContent: song titles are never parsed as HTML
    return node;
  }

  function render(host) {
    var seeds = (host.getAttribute("data-seeds") || "").split(",").map(function (s) { return s.trim(); }).filter(Boolean);
    if (!seeds.length) return;
    var count = Math.max(1, Math.min(20, parseInt(host.getAttribute("data-count") || "5", 10)));
    var tenant = host.getAttribute("data-tenant");
    var color = host.getAttribute("data-color") || "#7555c5";
    var root = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;
    var style = el("style", {}, ".s{font:14px/1.4 system-ui,sans-serif;border:1px solid #e5e7eb;border-radius:14px;padding:12px;max-width:420px}" +
      ".h{font-weight:700;margin:0 0 8px;color:" + color + "}.i{display:flex;justify-content:space-between;gap:8px;padding:6px 0;border-top:1px solid #f1f5f9}" +
      ".a{color:#64748b}.l{color:" + color + ";text-decoration:none}.f{margin-top:8px;font-size:11px;color:#94a3b8}");
    var box = el("div", { class: "s" });
    box.appendChild(el("p", { class: "h" }, "You might also like"));
    root.appendChild(style); root.appendChild(box);
    var headers = { "content-type": "application/json" };
    if (tenant) headers["x-tenant-id"] = tenant;
    fetch(api + "/v1/recommendations", { method: "POST", headers: headers, body: JSON.stringify({ seeds: seeds, count: count }) })
      .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
      .then(function (data) {
        data.items.forEach(function (item) {
          var row = el("div", { class: "i" });
          var left = el("div");
          left.appendChild(el("div", {}, item.song.name));
          left.appendChild(el("div", { class: "a" }, item.song.artist));
          row.appendChild(left);
          if (item.song.spotify_url) row.appendChild(el("a", { class: "l", href: item.song.spotify_url, target: "_blank", rel: "noopener" }, "Listen"));
          box.appendChild(row);
        });
        box.appendChild(el("div", { class: "f" }, "Recommendations by Sonora"));
      })
      .catch(function () { box.appendChild(el("div", { class: "a" }, "Recommendations are unavailable right now.")); });
  }

  function init() { Array.prototype.forEach.call(document.querySelectorAll("[data-sonora]"), render); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
