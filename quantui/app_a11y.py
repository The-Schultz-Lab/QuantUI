"""Keyboard and screen-reader support layered on the ipywidgets UI.

ipywidgets has no API for ARIA roles, ``aria-*`` attributes or ``tabindex``,
so this module adds them from the page, the same way the menu bar
(``app_menubar.MENUBAR_JS``) and the Help drawer (``app._HELP_ESC_JS``)
already add their Esc handling: one small script, installed once per page,
that finds QuantUI's widgets by their CSS classes. Nothing here changes what
a widget does; every action still goes through the widget's own button.

What it adds (UI/UX review 2026-12-05, UX-22, UX-23, UX-26):

- **Menu bar semantics:** ``role="menubar"`` / ``"menu"`` / ``"menuitem"``,
  ``aria-haspopup`` and ``aria-expanded`` on the titles, ``aria-disabled`` on
  unavailable items, and ``aria-describedby`` pointing at the muted line
  under an unavailable item that says why.
- **Menu keyboard navigation:** ArrowDown / ArrowUp open a menu and move
  through its enabled items, ArrowLeft / ArrowRight move between menus,
  Home / End jump to the first / last item, Esc closes the menu (the existing
  handler) and puts focus back on its title, Tab closes it.
- **Setup dialog:** ``role="dialog"`` and ``aria-modal``; focus moves into
  the dialog when it opens, Tab stays inside it, and focus returns to the
  control that opened it when it closes.
- **Run status announcements:** a visually hidden ``role="status"`` live
  region (:func:`build_live_region`) that :func:`announce` fills when Run is
  clicked, and when a run starts, finishes or fails.
- **Names for icon-only buttons:** a button whose text is empty or only a
  glyph ("?", an arrow, a trash or refresh icon) gets its tooltip as its
  ``aria-label``. :func:`unnamed_controls` lists any icon-only button or
  description-less field that has no tooltip to take a name from.
- **Shorter tab path:** the header status chip (a display, not a control) is
  taken out of the Tab order, and a "Skip to molecule input" link becomes
  visible on the first Tab press (:func:`skip_link_html`).

Limits: the menus are still ipywidgets Buttons, so the roles are applied
after the widgets render (on load, then after every click or key press).
Screen-reader output needs a check with a real screen reader; it cannot be
verified headless.
"""

from __future__ import annotations

import html as _html
import logging
import re
from typing import Any

import ipywidgets as widgets

logger = logging.getLogger(__name__)

LIVE_REGION_CLASS = "quantui-sr-live"
SR_ONLY_CLASS = "quantui-sr-only"
SKIP_LINK_CLASS = "quantui-skip-link"
STATUS_CHIP_CLASS = "quantui-status-chip"

A11Y_CSS = f"""
/* Accessibility helpers (app_a11y) --------------------------------------- */
.{SR_ONLY_CLASS} {{
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    padding: 0 !important;
    margin: -1px !important;
    overflow: hidden !important;
    clip: rect(0, 0, 0, 0) !important;
    white-space: nowrap !important;
    border: 0 !important;
}}
a.{SKIP_LINK_CLASS} {{
    position: absolute;
    left: -9999px;
    top: 0;
}}
a.{SKIP_LINK_CLASS}:focus {{
    left: 8px;
    top: 8px;
    z-index: 2000;
    padding: 6px 12px;
    background: var(--q-bg-panel);
    color: var(--q-text-strong);
    border: 2px solid var(--q-accent-info);
    border-radius: 4px;
    font-size: 13px;
    text-decoration: none;
}}
"""

# Installed once per page (guarded by a window flag). Class names are
# substituted by a11y_js(). ES5 only, like the other page scripts.
_A11Y_JS = r"""
(function(){
  if (window.__quantuiA11y) { return; }
  window.__quantuiA11y = true;
  var BAR=".__BAR__", MENU=".__MENU__", TITLE=".__TITLE__", LIST=".__LIST__",
      ITEM=".__ITEM__", OPEN="__OPEN__", PANEL=".__PANEL__", BODY=".__BODY__",
      BACKDROP=".__BACKDROP__", LIVE=".__LIVE__", CHIP=".__CHIP__",
      REASON=".__REASON__";
  var FOCUSABLE="button:not(:disabled), select:not(:disabled), "+
      "input:not(:disabled):not([type=hidden]), textarea:not(:disabled), "+
      "a[href], [tabindex]:not([tabindex='-1'])";
  function shown(el){ return !!el && el.offsetParent !== null; }
  function all(sel, root){
    return Array.prototype.slice.call((root||document).querySelectorAll(sel));
  }
  function set(el, k, v){ if (el.getAttribute(k) !== v) { el.setAttribute(k, v); } }

  // ── Roles and states ────────────────────────────────────────────────
  function roles(){
    all(BAR).forEach(function(b){ set(b,"role","menubar"); set(b,"aria-label","Main menu"); });
    all(TITLE).forEach(function(t){
      set(t,"role","menuitem"); set(t,"aria-haspopup","menu");
      set(t,"aria-expanded", t.classList.contains(OPEN) ? "true" : "false");
    });
    all(LIST).forEach(function(l){
      set(l,"role","menu");
      var m=l.closest(MENU), t=m && m.querySelector(TITLE);
      if (t) { set(l,"aria-label", t.textContent.trim()); }
      Array.prototype.forEach.call(l.children, function(c){
        // The reason line is read as the item's description instead.
        if (c.matches(REASON)) { set(c,"aria-hidden","true"); }
        else if (!c.matches(ITEM)) { set(c,"role","presentation"); }
      });
    });
    all(ITEM).forEach(function(i){
      set(i,"role","menuitem");
      set(i,"tabindex","-1");
      set(i,"aria-disabled", i.disabled ? "true" : "false");
      // Unavailable item: its muted reason line (the next sibling) becomes
      // its accessible description (UX-22).
      var r=i.nextElementSibling, s=r && r.matches(REASON) && r.querySelector("[id]");
      if (i.disabled && s && shown(r)) { set(i,"aria-describedby", s.id); }
      else if (i.hasAttribute("aria-describedby")) { i.removeAttribute("aria-describedby"); }
    });
    all(PANEL).forEach(function(p){
      set(p,"role","dialog"); set(p,"aria-modal","true");
      set(p,"aria-label","Calculation setup");
    });
    all(LIVE).forEach(function(r){
      set(r,"role","status"); set(r,"aria-live","polite"); set(r,"aria-atomic","true");
    });
    all(CHIP).forEach(function(c){ set(c,"tabindex","-1"); set(c,"aria-hidden","true"); });
    iconNames();
    // Hidden JS-bridge fields (PNG captures, atom picks): not for people.
    all('[class$="__INBOX__"] textarea, [class*="__INBOX__ "] textarea').forEach(function(t){
      set(t,"tabindex","-1"); set(t,"aria-hidden","true");
    });
    dialogFocus();
  }
  // Icon-only and glyph buttons ("?", arrows, the trash and refresh icons,
  // viewer steppers): their text says nothing, so their tooltip becomes
  // their accessible name. Buttons with real text keep it.
  var GLYPH=/^[^A-Za-z0-9]{0,3}$/;
  function iconNames(){
    all("button").forEach(function(b){
      var tip=b.getAttribute("title"), auto=b.getAttribute("data-quantui-aria") === "1";
      if (tip && GLYPH.test((b.textContent || "").trim())) {
        if (b.getAttribute("aria-label") !== tip) {
          b.setAttribute("aria-label", tip); b.setAttribute("data-quantui-aria","1");
        }
      } else if (auto) {
        b.removeAttribute("aria-label"); b.removeAttribute("data-quantui-aria");
      }
    });
  }
  function later(){ [60, 250, 700].forEach(function(ms){ setTimeout(roles, ms); }); }
  // Voila renders widgets progressively: keep applying for a while after load.
  var boot=0, bootTimer=setInterval(function(){ roles(); if (++boot > 40) { clearInterval(bootTimer); } }, 500);
  document.addEventListener("click", later, true);
  document.addEventListener("keyup", later, true);

  // ── Setup dialog: focus in, Tab trapped, focus back ──────────────────
  var dlgOpen=false, opener=null;
  function dialogFocus(){
    var bd=document.querySelector(BACKDROP), open=shown(bd);
    if (open && !dlgOpen) {
      dlgOpen=true;
      if (!opener) { opener=document.activeElement; }
      var body=bd.querySelector(BODY), first=body && all(FOCUSABLE, body).filter(shown)[0];
      if (first) { first.focus(); }
    } else if (!open && dlgOpen) {
      dlgOpen=false;
      if (opener && shown(opener) && document.contains(opener)) { opener.focus(); }
      opener=null;
    }
  }
  document.addEventListener("focusin", function(e){
    if (!dlgOpen) { opener = e.target; }
  }, true);

  // ── Menu keyboard navigation ────────────────────────────────────────
  function titles(){ return all(BAR+" "+TITLE).filter(shown); }
  function listOf(t){ var m=t && t.closest(MENU); return m && m.querySelector(LIST); }
  function titleOf(el){ var m=el && el.closest(MENU); return m && m.querySelector(TITLE); }
  function items(list){ return all(ITEM, list).filter(function(b){ return shown(b) && !b.disabled; }); }
  function whenOpen(t, which){
    var l=listOf(t), n=0;
    (function go(){
      n++;
      if (shown(l)) {
        roles();
        var its=items(l);
        if (its.length) { (which === "last" ? its[its.length-1] : its[0]).focus(); }
        return;
      }
      if (n < 40) { setTimeout(go, 50); }
    })();
  }
  function openMenu(t, which){
    if (!shown(listOf(t))) { t.click(); }
    whenOpen(t, which);
  }
  function openTitle(){ return document.querySelector(BAR+" ."+OPEN); }
  document.addEventListener("keydown", function(e){
    var t=e.target;
    if (!t || !t.closest) { return; }
    if (dlgOpen && e.key === "Tab") {
      var panel=document.querySelector(PANEL), f=panel ? all(FOCUSABLE, panel).filter(shown) : [];
      if (f.length) {
        var first=f[0], last=f[f.length-1];
        if (!panel.contains(t)) { e.preventDefault(); first.focus(); }
        else if (e.shiftKey && t === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && t === last) { e.preventDefault(); first.focus(); }
      }
      return;
    }
    var title=t.closest(TITLE), item=t.closest(ITEM);
    if (!title && !item) { return; }
    var ts=titles();
    if (title) {
      var i=ts.indexOf(title);
      if (e.key === "ArrowDown") { e.preventDefault(); openMenu(title, "first"); }
      else if (e.key === "ArrowUp") { e.preventDefault(); openMenu(title, "last"); }
      else if (e.key === "Enter" || e.key === " ") {
        // The native click toggles the menu; focus its first item once open.
        if (!shown(listOf(title))) { whenOpen(title, "first"); }
      }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        var nxt=ts[(i + (e.key === "ArrowRight" ? 1 : ts.length - 1)) % ts.length];
        var wasOpen=!!openTitle();
        nxt.focus();
        if (wasOpen) { openMenu(nxt, "first"); }
      }
      else if (e.key === "Home") { e.preventDefault(); ts[0].focus(); }
      else if (e.key === "End") { e.preventDefault(); ts[ts.length-1].focus(); }
      return;
    }
    var own=titleOf(item), its=items(listOf(own)), k=its.indexOf(item);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (its.length) {
        var step=(e.key === "ArrowDown") ? 1 : its.length - 1;
        its[(k + step) % its.length].focus();
      }
    } else if (e.key === "Home") { e.preventDefault(); if (its.length) { its[0].focus(); } }
    else if (e.key === "End") { e.preventDefault(); if (its.length) { its[its.length-1].focus(); } }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      var j=ts.indexOf(own);
      var other=ts[(j + (e.key === "ArrowRight" ? 1 : ts.length - 1)) % ts.length];
      other.focus(); openMenu(other, "first");
    } else if (e.key === "Escape") {
      // MENUBAR_JS (registered first) has already closed the menu.
      if (own) { setTimeout(function(){ own.focus(); }, 0); }
    } else if (e.key === "Tab") {
      var o=openTitle(); if (o) { o.click(); }
    } else if (e.key === "Enter" || e.key === " ") {
      // The item runs its action and the menu closes; if nothing else took
      // focus, give it back to the menu title rather than the page.
      setTimeout(function(){
        var a=document.activeElement;
        if ((!a || a === document.body || !shown(a)) && own) { own.focus(); }
      }, 300);
    }
  });
  roles();
})();
"""


def a11y_js() -> str:
    """The page-level accessibility script, with QuantUI's class names."""
    from quantui.app_menubar import (
        MENU_CLASS,
        MENU_ITEM_CLASS,
        MENU_LIST_CLASS,
        MENU_OPEN_CLASS,
        MENU_REASON_CLASS,
        MENU_TITLE_CLASS,
        MENUBAR_CLASS,
    )
    from quantui.app_setup_dialog import BACKDROP_CLASS, BODY_CLASS, PANEL_CLASS

    subs = {
        "__BAR__": MENUBAR_CLASS,
        "__MENU__": MENU_CLASS,
        "__TITLE__": MENU_TITLE_CLASS,
        "__LIST__": MENU_LIST_CLASS,
        "__ITEM__": MENU_ITEM_CLASS,
        "__OPEN__": MENU_OPEN_CLASS,
        "__PANEL__": PANEL_CLASS,
        "__BODY__": BODY_CLASS,
        "__BACKDROP__": BACKDROP_CLASS,
        "__LIVE__": LIVE_REGION_CLASS,
        "__CHIP__": STATUS_CHIP_CLASS,
        "__REASON__": MENU_REASON_CLASS,
        "__INBOX__": BRIDGE_CLASS_SUFFIX,
    }
    js = _A11Y_JS
    # Longest first, so __BAR__ cannot eat part of __BACKDROP__.
    for key in sorted(subs, key=len, reverse=True):
        js = js.replace(key, subs[key])
    return js


# ---------------------------------------------------------------------------
# Accessible names
# ---------------------------------------------------------------------------

# Hidden textareas the page writes into (PNG captures, atom picks) carry a
# class ending in this; the page script takes them out of the Tab order and
# hides them from screen readers.
BRIDGE_CLASS_SUFFIX = "-inbox"

# Same test as GLYPH in the page script: no letters or digits to read out.
_GLYPH_ONLY = re.compile(r"^[^A-Za-z0-9]{0,3}$")

# Fields that take their accessible name from a description, else from the
# tooltip (ipywidgets 8 sets ``title`` on a description-less field).
_NAMED_FIELDS = (
    widgets.Dropdown,
    widgets.Select,
    widgets.SelectMultiple,
    widgets.Text,
    widgets.Textarea,
    widgets.FloatText,
    widgets.IntText,
    widgets.BoundedFloatText,
    widgets.BoundedIntText,
    widgets.IntSlider,
    widgets.FloatSlider,
    widgets.Checkbox,
    widgets.ToggleButton,
)


def _walk_widgets(roots: Any) -> list:
    seen: set = set()
    out: list = []
    stack = list(roots)
    while stack:
        w = stack.pop()
        if not isinstance(w, widgets.Widget) or id(w) in seen:
            continue
        seen.add(id(w))
        out.append(w)
        stack.extend(getattr(w, "children", ()) or ())
    return out


def unnamed_controls(roots: Any) -> list:
    """Controls under *roots* that a screen reader could not name.

    An icon-only or glyph button ("?", an arrow, a trash icon) or a
    ToggleButtons option without a tooltip, and a field with neither a
    description nor a tooltip. Returns ``(widget, why)`` pairs.
    """
    found = []
    for w in _walk_widgets(roots):
        if isinstance(w, widgets.Button):
            if (
                _GLYPH_ONLY.match((w.description or "").strip())
                and not (w.tooltip or "").strip()
            ):
                found.append((w, f"icon-only button {w.icon!r} has no tooltip"))
        elif isinstance(w, widgets.ToggleButtons):
            labels = [str(lbl) for lbl in getattr(w, "_options_labels", ())]
            tips = list(w.tooltips or ())
            for i, lbl in enumerate(labels):
                tip = tips[i] if i < len(tips) else ""
                if _GLYPH_ONLY.match(lbl.strip()) and not str(tip).strip():
                    found.append((w, f"option {i} ({lbl!r}) has no tooltip"))
        elif isinstance(w, _NAMED_FIELDS):
            if any(c.endswith(BRIDGE_CLASS_SUFFIX) for c in w._dom_classes):
                continue  # hidden JS bridge, hidden from screen readers
            names = (
                w.description,
                getattr(w, "tooltip", None),
                getattr(w, "placeholder", None),
            )
            # ipywidgets' default placeholder is a zero-width space.
            if not any(str(n or "").replace("\u200b", "").strip() for n in names):
                found.append(
                    (
                        w,
                        f"{type(w).__name__} has no description, tooltip or placeholder",
                    )
                )
    return found


# ---------------------------------------------------------------------------
# Skip link
# ---------------------------------------------------------------------------

# Focus the first control of the molecule input on the Calculate tab,
# selecting that tab first if needed. Single quotes only: it sits in a
# "-quoted onclick attribute (widgets.HTML keeps inline handlers).
_SKIP_JS = (
    "event.preventDefault();"
    "function vis(e){return !!e&&e.offsetParent!==null;}"
    "function target(){var c=document.querySelector('.quantui-mol-input');"
    "if(!vis(c)){return null;}"
    "var f=c.querySelectorAll('input:not([type=hidden]),select,textarea,button');"
    "for(var i=0;i<f.length;i++){if(vis(f[i])&&!f[i].disabled){return f[i];}}"
    "return null;}"
    "var t=target();"
    "if(!t){var tabs=document.querySelectorAll('.lm-TabBar-tab');"
    "for(var i=0;i<tabs.length;i++){if(tabs[i].textContent.trim()==='Calculate')"
    "{['pointerdown','mousedown','pointerup','mouseup'].forEach(function(k)"
    "{tabs[i].dispatchEvent(new MouseEvent(k,{bubbles:true,button:0}));});"
    "break;}}}"
    "var n=0;(function go(){n++;var t=target();"
    "if(t){t.focus();t.scrollIntoView({block:'center'});return;}"
    "if(n<30){setTimeout(go,60);}})();"
)


def skip_link_html() -> str:
    """A "Skip to molecule input" link, visible only while it has focus."""
    return (
        f'<a href="#" class="{SKIP_LINK_CLASS}" onclick="{_SKIP_JS}">'
        "Skip to molecule input</a>"
    )


# ---------------------------------------------------------------------------
# Live region
# ---------------------------------------------------------------------------


def build_live_region(app: Any) -> Any:
    """The visually hidden status region screen readers announce from."""
    region = widgets.HTML(value="")
    region.add_class(LIVE_REGION_CLASS)
    region.add_class(SR_ONLY_CLASS)
    app._a11y_live = region
    app._a11y_last_job = None
    return region


def announce(app: Any, text: str) -> None:
    """Put *text* in the live region (screen readers read it out politely)."""
    region = getattr(app, "_a11y_live", None)
    if not isinstance(region, widgets.HTML):
        return
    region.value = f"<span>{_html.escape(str(text))}</span>"


_JOB_ANNOUNCEMENTS = {
    "starting": "Starting the calculation…",
    "running": "{label}",
    "done": "Calculation finished. Results are ready.",
    "failed": "Calculation failed. See the Calculate tab for the reason.",
}


def announce_job_state(app: Any, key: str, label: str) -> None:
    """Announce a run starting, finishing or failing (once per change)."""
    if key == getattr(app, "_a11y_last_job", None):
        return
    previous = getattr(app, "_a11y_last_job", None)
    app._a11y_last_job = key
    if previous is None and key == "idle":
        return  # start-up: nothing happened yet
    template = _JOB_ANNOUNCEMENTS.get(key)
    if template is None:
        return
    announce(app, template.format(label=label))


__all__ = [
    "A11Y_CSS",
    "LIVE_REGION_CLASS",
    "SKIP_LINK_CLASS",
    "SR_ONLY_CLASS",
    "a11y_js",
    "announce",
    "announce_job_state",
    "build_live_region",
    "skip_link_html",
    "unnamed_controls",
]
