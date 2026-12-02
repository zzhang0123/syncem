(() => {
  const root = document.documentElement;
  const diagram = document.querySelector(".diagram-container");
  const svg = diagram?.querySelector(":scope > svg");
  const toolbar = document.querySelector(".toolbar");
  const header = document.querySelector(".header");
  const controls = diagram?.querySelector(".diagram-nav");
  if (!svg || !toolbar || !header || !controls || root.dataset.embed === "true") return;

  const narrow = matchMedia("screen and (max-width: 1023px)");
  const wideDiagram = diagram.getAttribute("data-wide-diagram");
  const { width, height } = svg.viewBox.baseVal;
  let frame;

  function fitViewer() {
    root.toggleAttribute("data-syncem-fit", narrow.matches);
    // The stock wide-diagram mode uses horizontal scrolling on mobile.
    // A fitted SVG uses the normal transform-based camera instead.
    if (narrow.matches) {
      diagram.removeAttribute("data-wide-diagram");
    } else if (wideDiagram !== null) {
      diagram.setAttribute("data-wide-diagram", wideDiagram);
    }
    if (!narrow.matches) {
      diagram.style.removeProperty("--syncem-fit-width");
      return;
    }

    const panelStyle = getComputedStyle(diagram);
    const controlStyle = getComputedStyle(controls);
    const top = diagram.getBoundingClientRect().top + window.scrollY;
    const panelChrome = ["paddingTop", "paddingBottom", "borderTopWidth", "borderBottomWidth"]
      .reduce((sum, name) => sum + parseFloat(panelStyle[name]), 0);
    const controlHeight = controls.offsetHeight +
      parseFloat(controlStyle.marginTop) + parseFloat(controlStyle.marginBottom);
    const bodyPadding = parseFloat(getComputedStyle(document.body).paddingBottom);
    const available = window.innerHeight - top - panelChrome - controlHeight - bodyPadding;
    // A very short window can still scroll vertically rather than hiding the diagram.
    const fittedWidth = Math.floor(Math.max(96, available) * width / height);
    diagram.style.setProperty("--syncem-fit-width", `${fittedWidth}px`);
  }

  function scheduleFit() {
    if (frame !== undefined) return;
    frame = requestAnimationFrame(() => {
      frame = undefined;
      fitViewer();
    });
  }

  fitViewer();
  // Update the SVG size before Archify clamps its camera in the next frame.
  window.addEventListener("resize", fitViewer);
  const observer = new ResizeObserver(scheduleFit);
  [toolbar, header, controls].forEach((element) => observer.observe(element));

  if (root.hasAttribute("data-syncem-opening")) {
    const reveal = () => document.dispatchEvent(new Event("syncem-viewer-ready"));
    const { readerLayout, viewerChromeLayout } = window.Archify ?? {};
    Promise.all([readerLayout?.whenStable?.(), viewerChromeLayout?.whenStable?.()])
      .then(reveal, reveal);
  }
})();
