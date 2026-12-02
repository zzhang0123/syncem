// Keep the Read the Docs version menu in page flow.
(() => {
  if (!document.querySelector('meta[name="readthedocs-project-slug"]')) return;

  async function enhance(flyout) {
    // Read the Docs renders the menu asynchronously in its Lit element.
    await flyout.updateComplete;
    const shadow = flyout.shadowRoot;
    const header = shadow?.querySelector(".container > header");
    const panel = shadow?.querySelector(".container > main");
    if (!header || !panel || shadow.querySelector("style[data-syncem-flyout]")) return;

    const style = document.createElement("style");
    style.dataset.syncemFlyout = "";
    style.textContent = `
      :host {
        display: block;
        inline-size: fit-content;
        max-inline-size: calc(100% - 2rem);
        margin: 1rem auto;
        grid-column: 1 / -1;
      }
      :host > .container {
        box-sizing: border-box;
        position: static;
        max-inline-size: 100%;
        max-block-size: none;
        overflow: visible;
        overflow-wrap: anywhere;
      }
      :host > .container > header {
        position: static;
      }
      :host > .container > header:focus-visible {
        outline: 2px solid currentColor;
        outline-offset: 2px;
      }
    `;
    shadow.append(style);

    // Archify budgets its cards region when fitting the diagram. A menu
    // outside it adds page overflow without contributing to that budget.
    const viewerCards = document.querySelector(".container > .diagram-container + .cards");
    if (viewerCards) {
      flyout.classList.add("no-print");
      viewerCards.append(flyout);
    }

    // Expose the native disclosure to keyboards and assistive technology.
    if (header.hasAttribute("role") || header.querySelector("button")) return;
    header.setAttribute("role", "button");
    header.tabIndex = 0;
    header.setAttribute("aria-label", "Documentation version menu");
    panel.id ||= "syncem-version-menu";
    header.setAttribute("aria-controls", panel.id);
    header.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        header.click();
      }
    });
    const syncExpanded = () => {
      const expanded = !panel.classList.contains("closed");
      const wasExpanded = header.getAttribute("aria-expanded");
      header.setAttribute("aria-expanded", String(expanded));
      if (expanded && wasExpanded === "false") {
        flyout.scrollIntoView({ block: "nearest" });
      }
    };
    syncExpanded();
    const scheduleSync = () => requestAnimationFrame(syncExpanded);
    window.addEventListener("click", scheduleSync);
    document.addEventListener("readthedocs-flyout-show", scheduleSync);
    document.addEventListener("readthedocs-flyout-hide", scheduleSync);
  }

  function attach() {
    const flyout = document.querySelector("readthedocs-flyout");
    if (!flyout) return false;
    enhance(flyout).catch((error) => {
      console.warn("Could not integrate the Read the Docs version menu.", error);
    });
    return true;
  }

  if (attach()) return;
  // The hosted Addons script appends its custom element after loading its data.
  const observer = new MutationObserver(() => {
    if (attach()) observer.disconnect();
  });
  observer.observe(document.body, { childList: true });
})();
