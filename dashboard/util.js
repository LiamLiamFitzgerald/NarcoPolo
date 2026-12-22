// Helpers shared by the overview, planner, reports and 3D map (#441). Formatting only: every number comes from export.
(() => {
"use strict";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pad = n => String(n).padStart(2, "0");
const latlon = s => `${Math.abs(s.lat).toFixed(2)}° ${s.lat < 0 ? "S" : "N"} ${Math.abs(s.lon).toFixed(2)}° ${s.lon < 0 ? "W" : "E"}`;
// export's readable place ("12 km NE of Drogheda"); the position where export gave none
const place = s => s.place ?? latlon(s);
// "1 stop", "3 stops" (#523); pass the plural when it is not one + "s" ("1 pass", "2 passes")
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
window.NPU = { esc, pad, latlon, place, plural };
})();
