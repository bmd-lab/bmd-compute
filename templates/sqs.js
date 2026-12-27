(() => {
  const $ = (id) => document.getElementById("sq" + id);
  const val = (id) => $(id).value,
    num = (id) => Number(val(id)),
    checked = (id) => $(id).checked;
  const esc = (s) =>
    String(s).replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const fmt = (x) => Number(x.toFixed(6));
  const system = () => document.querySelector("[name=sqSystem]:checked")?.value;
  const message = (text) => ($("Message").textContent = text);
  const show = (id, yes) => ($(id).hidden = !yes);
  const table = (headers, rows) =>
    '<div class="scroll"><table><thead><tr>' +
    headers.map((h) => "<th>" + esc(h) + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .map(
        (row) =>
          "<tr>" + row.map((x) => "<td>" + esc(x) + "</td>").join("") + "</tr>",
      )
      .join("") +
    "</tbody></table></div>";
  const lattice = (p) =>
    "a, b, c = " +
    p.lattice.slice(0, 3).map(fmt).join(", ") +
    " Å · α, β, γ = " +
    p.lattice.slice(3).map(fmt).join(", ") +
    "° · " +
    fmt(p.volume) +
    " Å³";
  let parent,
    token,
    review,
    groups = [],
    job,
    record,
    preview,
    delay,
    poll,
    revision = 0,
    units = "100";
  async function api(path, data = {}) {
    const res = await fetch("/sqs/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    const payload = await res.json();
    if (!res.ok)
      throw Error(
        Array.isArray(payload.detail)
          ? payload.detail
              .map((e) => e.loc.slice(1).join(".") + " " + e.msg)
              .join(" · ")
          : payload.detail,
      );
    return payload;
  }
  function action(id, fn) {
    $(id).onclick = async () => {
      $(id).disabled = true;
      message("Working…");
      try {
        await fn();
        message("");
      } catch (e) {
        message(e.message);
      } finally {
        $(id).disabled = false;
      }
    };
  }
  function sourceFields() {
    show("SourceFields", !!system());
    const slab = system() === "slab";
    const prototype = (s) => ["bcc", "fcc", "hcp"].includes(s);
    for (const o of $("Source").options)
      o.disabled = slab && prototype(o.value);
    if (slab && prototype(val("Source"))) $("Source").value = "poscar";
    const s = val("Source"),
      file = ["poscar", "cif"].includes(s);
    show("Paste", file);
    show("Upload", file);
    show("IdLabel", !file);
    show("ALabel", prototype(s));
    show("CLabel", s === "hcp");
    show("PrimitiveLabel", !slab);
    $("IdName").textContent = prototype(s)
      ? "Element"
      : s === "mp"
        ? "Materials Project ID"
        : "SLURM job ID";
    show("Config", false);
    parent = null;
    revision++;
  }
  $("Parent").oninput = sourceFields;
  $("File").onchange = async () => {
    const f = $("File").files[0];
    if (f) {
      if (f.size > 2000000) return message("Please choose a file under 2 MB.");
      $("Text").value = await f.text();
      $("Source").value = /\.cif$/i.test(f.name) ? "cif" : "poscar";
      sourceFields();
    }
  };
  action("Load", async () => {
    const rev = revision;
    const data = await api("parent", {
      system: system(),
      source: val("Source"),
      value: $("Paste").hidden ? val("Id") : val("Text"),
      a: num("A"),
      c: num("C") || null,
      primitive: system() === "bulk" && checked("Primitive"),
    });
    if (rev === revision) load(data);
  });

  function viewer(id, cif) {
    const el = $(id);
    el.innerHTML =
      '<div class="viewer"></div><div class="bar"></div><div class="bar"></div>';
    const [canvas, bar, legend] = el.children;
    if (!window.$3Dmol) {
      canvas.textContent =
        "3Dmol unavailable. Check your connection to 3Dmol.org.";
      return;
    }
    try {
      const v = $3Dmol.createViewer(canvas, { backgroundColor: "white" });
      const model = v.addModel(cif, "cif", { doAssembly: false });
      const palette = [
        "#2764cc",
        "#db6224",
        "#349775",
        "#8043a4",
        "#dbaf28",
        "#ce486e",
        "#586476",
        "#599eb9",
      ];
      const elements = [...new Set(model.selectedAtoms({}).map((a) => a.elem))];
      const colors = Object.fromEntries(
        elements.map((s, i) => [s, palette[i % palette.length]]),
      );
      legend.innerHTML = elements
        .map(
          (s) =>
            '<span style="color:' + colors[s] + '">● ' + esc(s) + "</span>",
        )
        .join("");
      bar.innerHTML =
        '<label>Radius <input type="range" min="10" max="80" value="32"></label><label><input type="checkbox" checked> Cell</label><label>Copies<select><option>1</option><option>2</option><option>3</option></select></label>';
      const [radius, unit, copies] = bar.querySelectorAll("input,select");
      let current = model;
      function draw() {
        v.setStyle(
          {},
          {
            sphere: {
              scale: radius.value / 100,
              colorfunc: (a) => colors[a.elem],
            },
          },
        );
        v.removeUnitCell(current);
        if (unit.checked) v.addUnitCell(current);
        v.render();
      }
      radius.oninput = unit.onchange = draw;
      copies.onchange = () => {
        v.removeUnitCell(current);
        v.removeAllModels();
        current = v.addModel(cif, "cif");
        const n = Number(copies.value);
        const repeats = [n, n, n];
        if (parent.system === "slab")
          repeats[id === "Final" ? record.spec.axis : num("Axis")] = 1;
        if (n > 1) v.replicateUnitCell(...repeats, current);
        draw();
        v.zoomTo();
        v.render();
      };
      function button(title, fn) {
        const b = document.createElement("button");
        b.textContent = title;
        b.className = "secondary-button";
        b.onclick = fn;
        bar.append(b);
      }
      const initial = () => {
        const view = v.getView();
        view.splice(4, 4, 0, 0, 0, 1);
        v.setView(view);
        v.zoomTo();
      };
      for (const [i, name] of ["a", "b", "c"].entries())
        button(name, () => {
          initial();
          const [, , , alpha, beta, gamma] = (
            id === "Final" ? record.spec : id === "Cell" ? preview.spec : parent
          ).lattice.map((x) => (x * Math.PI) / 180);
          const y =
            (Math.cos(alpha) - Math.cos(beta) * Math.cos(gamma)) /
            Math.sin(gamma);
          const [x1, y1, z1] = [
            [1, 0, 0],
            [Math.cos(gamma), Math.sin(gamma), 0],
            [
              Math.cos(beta),
              y,
              Math.sqrt(Math.max(0, 1 - Math.cos(beta) ** 2 - y * y)),
            ],
          ][i];
          if (Math.hypot(x1, y1) > 1e-7)
            v.rotate((Math.acos(z1) * 180) / Math.PI, { x: y1, y: -x1, z: 0 });
          v.render();
        });
      if (parent.system === "slab") {
        const axis = id === "Final" ? record.spec.axis : num("Axis");
        const buttons = bar.querySelectorAll("button");
        button("Top", () => buttons[axis].click());
        button("Side", () => buttons[(axis + 1) % 3].click());
      }
      button("PNG", () => {
        const a = document.createElement("a");
        a.href = v.pngURI();
        a.download = "structure.png";
        a.click();
      });
      v.zoomTo();
      draw();
    } catch (e) {
      canvas.textContent = "Could not render this structure. " + e.message;
    }
  }
  function load(data, opt) {
    parent = data.parent;
    token = data.token;
    groups = [];
    units = "100";
    $("Units").value = units;
    show("Config", true);
    show("Confirm", false);
    $("ParentInfo").textContent =
      parent.formula +
      " · " +
      parent.sites.length +
      " sites · " +
      lattice(parent);
    $("Sites").innerHTML = table(
      ["Site", "Element", "Orbit", "a", "b", "c"],
      parent.sites.map((s, i) => [
        i + 1,
        s.element,
        s.orbit,
        ...s.xyz.map(fmt),
      ]),
    );
    show("AxisRow", parent.system === "slab");
    $("Axis").innerHTML = parent.gaps
      .map(
        (g, i) =>
          '<option value="' +
          i +
          '">' +
          "abc"[i] +
          " · " +
          fmt(g) +
          " Å gap</option>",
      )
      .join("");
    $("Axis").value = parent.axis;
    if (opt) {
      for (const key of [
        "axis",
        "mode",
        "size",
        "low",
        "high",
        "aspect",
        "distance",
        "tolerance",
        "pair",
        "triplet",
        "steps",
        "seed",
        "cpus",
        "memory",
        "queue",
        "walltime",
      ]) {
        $(
          ["cpus", "memory", "queue"].includes(key)
            ? key
            : key[0].toUpperCase() + key.slice(1),
        ).value = opt[key];
      }
      for (const key of ["compact", "tilted", "preserve"])
        $(key[0].toUpperCase() + key.slice(1)).checked = opt[key];
      groups = opt.groups.map((g) => ({
        sites: g.sites,
        rows: Object.entries(g.fractions).map(([s, v]) => [s, v * 100]),
      }));
    }
    matrix(opt?.matrix);
    picks();
    renderGroups();
    viewer("Viewer", parent.cif);
    changed();
  }
  function picks() {
    const taken = new Set(groups.flatMap((g) => g.sites)),
      options = new Map();
    parent.sites.forEach((s, i) => {
      if (taken.has(i)) return;
      const name =
        s.element + (val("Basis") === "orbit" ? " · site " + s.orbit : "");
      if (!options.has(name)) options.set(name, []);
      options.get(name).push(i);
    });
    $("Picks").innerHTML =
      [...options]
        .map(
          ([name, sites]) =>
            '<label class="chip"><input type="checkbox" value="' +
            sites.join(",") +
            '"> ' +
            esc(name) +
            " (" +
            sites.length +
            ")</label>",
        )
        .join("") || "All sites assigned";
  }
  $("Basis").onchange = picks;
  $("Group").onclick = () => {
    const sites = [...$("Picks").querySelectorAll(":checked")].flatMap(
      (input) => input.value.split(",").map(Number),
    );
    if (!sites.length)
      return message("Select one or more parent species or sites first.");
    const names = [...new Set(sites.map((i) => parent.sites[i].element))];
    if (names.length === 1) names.push("");
    groups.push({
      sites,
      rows: names.map((s) => [s, (Number(units) || 1) / names.length]),
    });
    picks();
    renderGroups();
    changed();
  };
  $("Units").onchange = () => {
    units = val("Units");
    for (const g of groups) {
      const sum = g.rows.reduce((a, r) => a + r[1], 0);
      if (sum) g.rows.forEach((r) => (r[1] *= (Number(units) || 1) / sum));
    }
    renderGroups();
    changed();
  };
  function renderGroups() {
    $("Groups").replaceChildren();
    groups.forEach((g, i) => {
      const div = document.createElement("div");
      div.className = "box";
      const names = [...new Set(g.sites.map((j) => parent.sites[j].element))];
      div.innerHTML =
        "<b>Group " +
        (i + 1) +
        " · " +
        esc(names.join(" + ")) +
        " · " +
        g.sites.length +
        " parent sites</b>";
      g.rows.forEach((row, index) => {
        const line = document.createElement("div");
        line.className = "grid";
        line.innerHTML =
          '<label>Element<input maxlength="2" value="' +
          esc(row[0]) +
          '"></label><label>Amount<input type="number" step="any" min="0" value="' +
          row[1] +
          '"></label><button class="secondary-button">Remove</button>';
        const [s, x] = line.querySelectorAll("input");
        s.oninput = () => (row[0] = s.value.trim());
        x.oninput = () => (row[1] = Number(x.value));
        line.querySelector("button").onclick = () => {
          g.rows.splice(index, 1);
          renderGroups();
          changed();
        };
        div.append(line);
      });
      const bar = document.createElement("div");
      bar.className = "bar";
      for (const [name, fn] of Object.entries({
        "+ Element": () => g.rows.push(["", 0]),
        "+ Vacancy": () => g.rows.push(["X", 0]),
        Equimolar: () =>
          g.rows.forEach((r) => (r[1] = (Number(units) || 1) / g.rows.length)),
        "Remove group": () => groups.splice(i, 1),
      })) {
        const b = document.createElement("button");
        b.textContent = name;
        b.className = "secondary-button";
        b.onclick = () => {
          fn();
          renderGroups();
          picks();
          changed();
        };
        bar.append(b);
      }
      div.append(bar);
      $("Groups").append(div);
    });
  }
  function matrix(values) {
    const axis = parent.system === "slab" ? num("Axis") : -1;
    $("Gap").textContent =
      "Slab thickness " +
      fmt(
        parent.volume / planeArea(parent.lattice, axis) -
          parent.gaps[num("Axis")],
      ) +
      " Å · All eligible layers";
    show("Matrix", val("Mode") !== "auto");
    show("Auto", val("Mode") === "auto");
    show("LowLabel", val("Size") === "range");
    $("Matrix").innerHTML = "";
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const input = document.createElement("input"),
          locked = i === axis || j === axis;
        input.type = "number";
        input.step = 1;
        input.disabled = locked;
        input.setAttribute("aria-label", "abc"[i] + "abc"[j]);
        input.value = locked
          ? Number(i === j)
          : (values?.[i][j] ?? (i === j ? 2 : 0));
        input.hidden = i !== j && val("Mode") !== "matrix";
        $("Matrix").append(input);
      }
  }
  function planeArea(p, k) {
    return k < 0
      ? 1
      : p[(k + 1) % 3] * p[(k + 2) % 3] * Math.sin((p[k + 3] * Math.PI) / 180);
  }
  $("Mode").onchange = () => {
    matrix();
    changed();
  };
  $("Size").onchange = () => show("LowLabel", val("Size") === "range");
  $("Axis").onchange = () => {
    matrix();
    viewer("Viewer", parent.cif);
    changed();
  };
  function options() {
    if (!groups.length)
      throw Error("Select sites and define at least one disordered group.");
    const entries = [...$("Matrix").children].map((e) => Number(e.value));
    return {
      groups: groups.map((g, i) => {
        const sum = g.rows.reduce((a, r) => a + r[1], 0);
        if (
          !sum ||
          g.rows.some((r) => !r[0] || r[1] < 0) ||
          new Set(g.rows.map((r) => r[0])).size !== g.rows.length
        )
          throw Error(
            "Group " + (i + 1) + " needs unique elements and valid amounts.",
          );
        if (units !== "ratio" && Math.abs(sum - Number(units)) > 1e-8)
          throw Error(
            "Group " +
              (i + 1) +
              " totals " +
              fmt(sum) +
              ". Expected " +
              units +
              ".",
          );
        return {
          sites: g.sites,
          fractions: Object.fromEntries(g.rows.map(([s, x]) => [s, x / sum])),
        };
      }),
      axis: num("Axis"),
      mode: val("Mode"),
      matrix: [entries.slice(0, 3), entries.slice(3, 6), entries.slice(6)],
      size: val("Size"),
      low: num("Low"),
      high: num("High"),
      compact: checked("Compact"),
      tilted: checked("Tilted"),
      preserve: checked("Preserve"),
      aspect: num("Aspect"),
      distance: num("Distance"),
      tolerance: num("Tolerance"),
      pair: num("Pair"),
      triplet: num("Triplet"),
      steps: num("Steps"),
      seed: num("Seed"),
      cpus: num("cpus"),
      memory: num("memory"),
      queue: val("queue"),
      walltime: val("Walltime"),
    };
  }
  function summary(s, actual) {
    const rows = s.groups.flatMap((g, i) =>
      Object.entries(g.counts).map(([name, n]) => {
        const count = actual ? actual[i][name] || 0 : n;
        const a =
            (count / Object.values(g.counts).reduce((x, y) => x + y, 0)) * 100,
          b = g.fractions[name] * 100;
        return [
          i + 1,
          name === "X" ? "Vacancy" : name,
          fmt(b),
          fmt(a),
          count,
          fmt(a - b),
        ];
      }),
    );
    return (
      "<b>" +
      s.sites +
      " sites · " +
      s.atoms +
      " atoms · " +
      (s.sites - s.atoms) +
      " vacancies</b><p>" +
      esc(s.matrix.map((row) => "[" + row.join(" ") + "]").join(" ")) +
      " · shortest image " +
      fmt(s.shortest) +
      " Å</p><p>" +
      lattice(s) +
      "</p><p>Smallest exact parent multiple: " +
      (s.minimum_exact_multiple || "outside site limit") +
      "</p>" +
      table(
        [
          "Group",
          "Species",
          "Target %",
          actual ? "Actual %" : "Planned %",
          "Count",
          "Δ pp",
        ],
        rows,
      ) +
      s.warnings.map((w) => "<p>" + esc(w) + "</p>").join("")
    );
  }
  function changed() {
    if (!parent) return;
    review = null;
    preview = null;
    show("Confirm", false);
    message("");
    $("Cell").replaceChildren();
    clearTimeout(delay);
    const rev = ++revision;
    let opt;
    try {
      opt = options();
    } catch (e) {
      $("Live").textContent = e.message;
      return;
    }
    $("Live").textContent = "Checking cell…";
    delay = setTimeout(async () => {
      try {
        const p = await api("plan/" + token + "?preview=true", opt);
        if (rev !== revision) return;
        preview = p;
        $("Live").innerHTML = summary(p.spec);
        if ($("Preview").open) viewer("Cell", p.cif);
      } catch (e) {
        if (rev === revision) $("Live").textContent = e.message;
      }
    }, 450);
  }
  $("Config").oninput = (e) => {
    if (!e.target.closest("#sqViewer,#sqCell,#sqConfirm")) changed();
  };
  $("Preview").ontoggle = () => {
    if (preview && $("Preview").open) viewer("Cell", preview.cif);
  };
  action("Review", async () => {
    const rev = revision,
      p = await api("plan/" + token, options());
    if (rev !== revision) return;
    review = p;
    const s = p.spec,
      r = s.resources;
    $("Summary").innerHTML =
      "<p>" +
      esc([s.system, s.reference, s.source].join(" · ")) +
      "</p>" +
      summary(s) +
      "<p>Pairs " +
      s.cutoffs[0] +
      " Å · Triplets " +
      s.cutoffs[1] +
      " Å · " +
      s.steps +
      " steps · Seed " +
      s.seed +
      "</p>" +
      "<p>" +
      (s.components["2"] || 0) +
      " pair components · " +
      (s.components["3"] || 0) +
      " triplet components</p>" +
      "<p>" +
      esc(r.partition) +
      " · " +
      r.ntasks +
      " CPU · " +
      r.mem_gb +
      " GB · " +
      esc(r.walltime) +
      "</p>";
    $("Accept").checked = false;
    show("AcceptLabel", s.adjusted);
    show("Confirm", true);
    $("Confirm").scrollIntoView({ behavior: "smooth" });
  });
  action("Submit", async () => {
    if (!review) throw Error("Review the calculation again.");
    const data = await api(
      "submit/" + review.token + "?accepted=" + checked("Accept"),
    );
    openJob(data.job, data.resume_code);
  });
  function plot(id, traces, title, x, y) {
    if (!window.Plotly) {
      $(id).textContent =
        "Plotly unavailable. Download the numerical data below.";
      return;
    }
    Plotly.newPlot(
      $(id),
      traces,
      {
        title: { text: title },
        xaxis: { title: { text: x } },
        yaxis: { title: { text: y } },
        legend: { orientation: "h" },
        margin: { t: 55, l: 72, r: 28, b: 70 },
      },
      { responsive: true, displaylogo: false },
    );
  }
  function analyze(r) {
    const d = r.result,
      s = r.spec;
    const link = (file, label) =>
      '<a href="/sqs/download/' +
      r.job +
      "/" +
      encodeURIComponent(file) +
      '">' +
      esc(label || file) +
      "</a>";
    $("Results").innerHTML = `
    <div class="bar">${link(s.stem + ".vasp", "Download POSCAR")} ${link("sqs-results.zip", "Download all (.zip)")}
    ${s.system === "bulk" ? '<form action="/analyze" method="post"><input type="hidden" name="output" value="relaxed_structure"><input type="hidden" name="fmt" value="poscar"><textarea hidden name="structure" id="sqTransfer"></textarea><button>Relax structure</button></form>' : "<p>Slab relaxation is disabled. The bulk recipe can change the vacuum spacing. Download the structure for a slab-specific workflow.</p>"}</div>
    <div id="sqFinal"></div>
    <h3>Verified composition</h3>${summary(s, d.counts)}
    <h3>SQS quality</h3>${table(
      ["Metric", "Value"],
      Object.entries(d.metrics).map(([k, v]) => [k, fmt(v)]),
    )}
    <details><summary>Pair and triplet correlations</summary>
    <div id="sqPairs" class="plot"></div><div id="sqTriplets" class="plot"></div>
    <div id="sqComponents"></div>${link("correlations.csv")}</details>
    <details><summary>Warren–Cowley short-range order</summary>
    <label>Distance shell and directed group pair<select id="sqShell"></select></label>
    <p class="hint">Zero indicates random mixing. Negative values indicate enrichment and positive values indicate depletion. Distances grouped at 0.0001 Å resolution.</p>
    <div id="sqHeat" class="plot"></div><div id="sqSro"></div>${link("sro.csv")}</details>
    <details><summary>Monte Carlo convergence</summary><div id="sqProgress" class="plot"></div>
    <small>ICET log samples every 1,000 steps (rounded to three decimals) and the recomputed final objective.</small> ${link("convergence.csv")}</details>
    <details><summary>Settings and provenance</summary><pre>${esc(JSON.stringify({ ...s, runtime: d.versions, occupationLabels: d.labels }, null, 2))}</pre></details>
    <details class="files"><summary>Download files</summary>${r.files.map((f) => link(f)).join("")}</details>`;
    if (s.system === "bulk") $("Transfer").value = r.poscar;
    viewer("Final", r.cif);
    const details = $("Results").querySelectorAll("details");
    details[0].ontoggle = () => {
      if (!details[0].open) return;
      for (const order of [2, 3]) {
        const rows = d.correlations.filter((x) => x.order === order);
        const traces = ["target", "actual"].map((key) => ({
          name: key,
          mode: "markers",
          x: rows.map((x) => x.radius * (order === 2 ? 2 : 1)),
          y: rows.map((x) => x[key]),
          text: rows.map(
            (x) => "Orbit " + x.orbit + " · Component " + x.component,
          ),
          marker: {
            symbol: key === "target" ? "circle-open" : "cross",
            size: key === "target" ? 12 : 7,
          },
        }));
        plot(
          order === 2 ? "Pairs" : "Triplets",
          traces,
          order === 2 ? "Pair correlations" : "Triplet correlations",
          order === 2 ? "Pair distance (Å)" : "ICET radius (Å)",
          "Correlation",
        );
      }
      $("Components").innerHTML = table(
        [
          "Order",
          "Orbit",
          "Component",
          "Basis",
          "Groups",
          "Radius (Å)",
          "Target",
          "SQS",
          "|Δ|",
        ],
        d.correlations.map((x) => [
          x.order,
          x.orbit,
          x.component,
          x.basis,
          x.sublattices,
          ...[x.radius, x.target, x.actual, x.error].map(fmt),
        ]),
      );
    };
    const key = (x) =>
      x.distance + " Å · Group " + x.source + " → " + x.destination;
    const shells = [...new Set(d.sro.map(key))];
    $("Shell").replaceChildren(...shells.map((x) => new Option(x, x)));
    function heat() {
      const rows = d.sro.filter((x) => key(x) === val("Shell"));
      const x = [...new Set(rows.map((r) => r.neighbor))],
        y = [...new Set(rows.map((r) => r.center))];
      const z = y.map((a) =>
        x.map(
          (b) =>
            rows.find((r) => r.center === a && r.neighbor === b)?.alpha ?? null,
        ),
      );
      const max = Math.max(0.01, ...rows.map((x) => Math.abs(x.alpha)));
      plot(
        "Heat",
        [
          {
            type: "heatmap",
            x,
            y,
            z,
            zmin: -max,
            zmax: max,
            colorscale: "RdBu",
            texttemplate: "%{z:.3f}",
          },
        ],
        "Short-range order",
        "Neighbor",
        "Center",
      );
      $("Sro").innerHTML = table(
        ["Center", "Neighbor", "Pairs", "Total", "α"],
        rows.map((x) => [x.center, x.neighbor, x.pairs, x.total, fmt(x.alpha)]),
      );
    }
    $("Shell").onchange = heat;
    details[1].ontoggle = () => {
      if (details[1].open) heat();
    };
    details[2].ontoggle = () => {
      if (details[2].open)
        plot(
          "Progress",
          [
            {
              mode: "lines+markers",
              x: d.convergence.map((x) => x.step),
              y: d.convergence.map((x) => x.best),
            },
          ],
          "Best objective",
          "Trial step",
          "Q",
        );
    };
  }
  async function refresh(code = "") {
    clearTimeout(poll);
    const current = job;
    const r = await api("status/" + job, { code });
    if (current === job) $("Access").value = "";
    if (current !== job) return;
    record = r;
    parent = r.parent;
    $("Status").textContent =
      "Job " +
      job +
      " · " +
      r.state +
      " · " +
      parent.system +
      " · " +
      r.spec.atoms +
      " atoms · " +
      (r.result
        ? fmt(r.result.seconds) + " s runtime"
        : Math.max(
            0,
            Math.round((Date.now() - Date.parse(r.spec.submitted)) / 1000),
          ) + " s since submission");
    const latest = [...r.log.matchAll(/MC step (\d+)\/(\d+)/g)].pop();
    if (latest && r.state === "RUNNING")
      $("Status").textContent += " · Step " + latest[1] + " of " + latest[2];
    if (
      ["FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "CANCELLED"].includes(
        r.state,
      )
    ) {
      $("Status").textContent +=
        " · Inspect the calculation log below before retrying.";
      $("Log").parentElement.open = true;
    }
    $("Log").textContent = r.log || "No log yet.";
    show("Edit", true);
    if (r.result) {
      show("Refresh", false);
      analyze(r);
    } else if (
      ["PENDING", "RUNNING", "COMPLETING", "CONFIGURING"].includes(r.state)
    ) {
      poll = setTimeout(
        () => refresh().catch((e) => message(e.message)),
        20000,
      );
    }
  }
  function openJob(id, issued = "", provided = "") {
    if (!/^\d+$/.test(id)) throw Error("Enter a numeric SLURM job ID.");
    job = id;
    $("JobId").value = id;
    $("Code").textContent = issued;
    show("Secret", !!issued);
    $("Secret").open = !!issued;
    clearTimeout(poll);
    revision++;
    history.replaceState(null, "", "/sqs?job=" + id);
    show("Setup", false);
    show("Job", true);
    show("Edit", false);
    show("Refresh", true);
    $("Results").replaceChildren();
    $("Status").textContent = "SLURM job " + job;
    $("Log").textContent = "";
    $("Job").scrollIntoView();
    refresh(provided).catch((e) => {
      if (job !== id) return;
      message(e.message);
      $("Resume").open = true;
    });
  }
  action("Find", () => openJob(val("JobId").trim(), "", val("Access").trim()));
  action("Refresh", refresh);
  action("Edit", async () => {
    const draft = await api("status/" + job + "?edit=true");
    clearTimeout(poll);
    job = null;
    history.replaceState(null, "", "/sqs");
    show("Job", false);
    show("Setup", true);
    $("Parent").hidden = true;

    load({ ...record, token: draft.token }, record.options);
    $("Config").scrollIntoView();
  });
  const initial = new URLSearchParams(location.search).get("job");
  if (initial && /^\d+$/.test(initial))
    window.addEventListener("load", () => openJob(initial));
})();
