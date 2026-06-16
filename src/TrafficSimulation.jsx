import React, { useState, useRef, useEffect, useCallback } from "react";

/**
 * Smart Junction System — Edge-AI Traffic Controller (Design-Thinking Prototype)
 * =============================================================================
 * A side-by-side 2D simulation comparing two 4-way intersections that receive
 * the EXACT SAME stream of vehicles (for a fair comparison):
 *
 *   LEFT  — "Traditional Fixed-Timer": lights cycle on a rigid round-robin timer
 *           (PHASE_TIME seconds per axis) no matter how many cars are queued.
 *
 *   RIGHT — "Smart Junction (Edge-AI)": an RL-style policy gives the green to the
 *           axis with the highest queue density, with min/max green guardrails.
 *           A Finite State Machine (FSM) sits ABOVE the policy and instantly
 *           seizes a lane for an emergency vehicle, holding it until the
 *           ambulance has cleared the box.
 *
 * Architecture notes
 * ------------------
 * - All fast-moving simulation state lives in a single useRef (`sim`). The
 *   render loop is a requestAnimationFrame driving two <canvas> elements.
 * - React state is used only for the UI (controls + metrics dashboard); the
 *   dashboard is refreshed on a throttle so we never re-render at 60fps.
 * - The two intersections are independent state objects inside `sim`, so they
 *   run concurrently but never share light/queue logic.
 *
 * Geometry uses a signed scalar `s` per vehicle: the distance of the vehicle's
 * center from the intersection center along its direction of travel. s starts
 * very negative (off-screen), increases toward 0 (the center), and keeps
 * growing until the vehicle leaves the far edge. This keeps queueing,
 * stop-lines, and "has cleared the box" checks to simple number comparisons.
 */

// ---------------------------------------------------------------------------
// Tunable constants
// ---------------------------------------------------------------------------
const CANVAS = 440; // logical canvas size (square)
const C = CANVAS / 2; // center coordinate
const ROAD = 96; // total road width (both lanes)
const LANE = 23; // lane-center offset from the road's centerline
const CAR_W = 15; // vehicle width (perpendicular to travel)
const CAR_L = 26; // vehicle length (along travel)
const GAP = 9; // min bumper gap between queued vehicles
const STOP_BACK = ROAD / 2 + 8; // distance from center to the stop line
const S_STOP = -(STOP_BACK + CAR_L / 2); // s at which a car's nose sits on the line
const S_CLEAR = STOP_BACK + CAR_L / 2; // s past which the car has cleared the box
const S_SPAWN = -(C + CAR_L); // s at the spawn edge (off-screen)
const S_EXIT = C + CAR_L; // s past which the car is fully gone

const SPEED = 118; // px/s for normal cars
const AMB_SPEED = 150; // px/s for the ambulance (a touch faster)

const PHASE_TIME = 5.0; // fixed-timer: seconds of green per axis
const ALL_RED = 0.6; // transition (both red) so the box can clear
const MIN_GREEN = 2.4; // smart: minimum green before it may switch
const MAX_GREEN = 9.0; // smart: force a switch to avoid starvation

const DENSITY = { Low: 0.6, Medium: 1.35, High: 2.4 }; // total cars/sec spawned

// Two non-conflicting movement phases. N+S move together; E+W move together.
const APPROACHES = ["N", "S", "E", "W"];
const AXIS = { N: "NS", S: "NS", E: "EW", W: "EW" };

// Map a vehicle's scalar s -> pixel position, per approach.
const project = {
  N: (s) => ({ x: C + LANE, y: C + s }), // from top, heading down (+y)
  S: (s) => ({ x: C - LANE, y: C - s }), // from bottom, heading up
  W: (s) => ({ x: C + s, y: C + LANE }), // from left, heading right (+x)
  E: (s) => ({ x: C - s, y: C - LANE }), // from right, heading left
};
const isVertical = (appr) => appr === "N" || appr === "S";

const CAR_COLORS = ["#5BC0EB", "#9BC53D", "#E6A23C", "#C792EA", "#56C2A6", "#F76C6C", "#B0BEC5"];
const rand = (n) => Math.floor(Math.random() * n);

// ---------------------------------------------------------------------------
// Factory: a fresh, empty intersection
// ---------------------------------------------------------------------------
function newIntersection() {
  return {
    cars: [], // {id, appr, s, speed, color, wait, emergency, clearedBox}
    phase: "NS", // currently green axis
    pendingPhase: null, // axis to switch to after the ALL_RED gap
    allRedLeft: 0, // remaining transition time
    greenElapsed: 0, // time current axis has been green
    timer: PHASE_TIME, // fixed-timer countdown
    cleared: 0, // total vehicles cleared
    sumWait: 0, // accumulated wait-time of cleared vehicles
  };
}

function newSim() {
  return {
    fixed: newIntersection(),
    smart: newIntersection(),
    time: 0, // sim clock (seconds)
    spawnAcc: 0, // spawn accumulator
    nextId: 1,
    // ambulance episode shared across both sides for a fair comparison
    amb: null, // {appr, spawnTime, fixedDelay, smartDelay}
    lastT: 0,
  };
}

// ---------------------------------------------------------------------------
// Light controllers
// ---------------------------------------------------------------------------

// Green if this approach's axis is currently green AND we're not mid-transition.
function isGreen(it, appr) {
  return it.allRedLeft <= 0 && it.phase === AXIS[appr];
}

// Begin a phase switch (always through a brief all-red).
function requestSwitch(it, targetAxis, redTime = ALL_RED) {
  if (it.phase === targetAxis && !it.pendingPhase) return;
  if (it.pendingPhase === targetAxis) return;
  it.pendingPhase = targetAxis;
  it.allRedLeft = redTime;
}

function advanceTransition(it, dt) {
  if (it.pendingPhase) {
    it.allRedLeft -= dt;
    if (it.allRedLeft <= 0) {
      it.phase = it.pendingPhase;
      it.pendingPhase = null;
      it.allRedLeft = 0;
      it.greenElapsed = 0;
      it.timer = PHASE_TIME;
    }
  }
}

// LEFT side — rigid round-robin. Green time is fixed regardless of demand.
function stepFixed(it, dt) {
  if (it.pendingPhase) {
    advanceTransition(it, dt);
    return;
  }
  it.greenElapsed += dt;
  it.timer -= dt;
  if (it.timer <= 0) {
    requestSwitch(it, it.phase === "NS" ? "EW" : "NS");
  }
}

// RIGHT side — Edge-AI policy + FSM emergency guardrail.
function stepSmart(it, dt, emergencyAxis) {
  if (it.pendingPhase) {
    advanceTransition(it, dt);
    return;
  }
  it.greenElapsed += dt;

  // --- FSM GUARDRAIL (highest priority) -----------------------------------
  // If an emergency vehicle is in the box's approach, seize its axis and hold.
  if (emergencyAxis) {
    if (it.phase !== emergencyAxis) requestSwitch(it, emergencyAxis, 0.25);
    return; // hold — ignore the density policy entirely
  }

  // --- RL-STYLE DENSITY POLICY --------------------------------------------
  const demand = { NS: 0, EW: 0 };
  for (const car of it.cars) {
    if (car.s <= S_STOP) demand[AXIS[car.appr]] += 1; // queued behind the line
  }
  const cur = it.phase;
  const other = cur === "NS" ? "EW" : "NS";

  if (it.greenElapsed >= MIN_GREEN) {
    const switchNow =
      demand[other] > demand[cur] || // other axis is busier
      (demand[cur] === 0 && demand[other] > 0) || // current axis is empty
      (it.greenElapsed >= MAX_GREEN && demand[other] > 0); // anti-starvation
    if (switchNow) requestSwitch(it, other);
  }
}

// ---------------------------------------------------------------------------
// Vehicle movement (car-following + stop-line) for one intersection
// ---------------------------------------------------------------------------
function moveCars(it, dt) {
  // Process per approach, leaders (largest s) first, so each car can see the
  // already-updated position of the car ahead of it.
  for (const appr of APPROACHES) {
    const lane = it.cars.filter((c) => c.appr === appr).sort((a, b) => b.s - a.s);
    let aheadS = Infinity; // s of the car directly ahead
    for (const car of lane) {
      const desired = car.s + car.speed * dt;
      let cap = desired;

      // Stop-line: only binds if red AND the nose hasn't crossed yet.
      if (!isGreen(it, appr) && car.s <= S_STOP) cap = Math.min(cap, S_STOP);

      // Car-following: keep a full car-length + gap behind the one ahead.
      if (aheadS !== Infinity) cap = Math.min(cap, aheadS - CAR_L - GAP);

      const newS = Math.max(car.s, cap);
      // Accumulate "wait time" whenever the car wanted to move but couldn't.
      if (desired - newS > 0.4 && car.s <= S_STOP) car.wait += dt;

      car.s = newS;
      aheadS = car.s;
    }
  }

  // Retire vehicles that have fully left the canvas; book their metrics.
  it.cars = it.cars.filter((car) => {
    if (car.s > S_EXIT) {
      it.cleared += 1;
      it.sumWait += car.wait;
      return false;
    }
    return true;
  });
}

// ---------------------------------------------------------------------------
// Spawning — identical stream pushed to BOTH intersections
// ---------------------------------------------------------------------------
function hasRoomToSpawn(it, appr) {
  // Don't overlap a car still sitting near the spawn edge.
  for (const car of it.cars) {
    if (car.appr === appr && car.s < S_SPAWN + (CAR_L + GAP) * 1.5) return false;
  }
  return true;
}

function spawnBoth(sim, appr, emergency = false) {
  const id = sim.nextId++;
  const color = CAR_COLORS[rand(CAR_COLORS.length)];
  const speed = emergency ? AMB_SPEED : SPEED;
  const make = () => ({ id, appr, s: S_SPAWN, speed, color, wait: 0, emergency, clearedBox: false });
  sim.fixed.cars.push(make());
  sim.smart.cars.push(make());
}

// ---------------------------------------------------------------------------
// Ambulance bookkeeping — record the moment each side clears the box
// ---------------------------------------------------------------------------
function trackAmbulance(sim) {
  const amb = sim.amb;
  if (!amb) return;
  for (const side of ["fixed", "smart"]) {
    const key = side + "Delay";
    if (amb[key] != null) continue; // already recorded
    const car = sim[side].cars.find((c) => c.emergency);
    if (car && !car.clearedBox && car.s > S_CLEAR) {
      car.clearedBox = true;
      amb[key] = sim.time - amb.spawnTime; // seconds from deploy to cleared
    }
  }
}

// ===========================================================================
// Component
// ===========================================================================
export default function TrafficSimulation() {
  const [running, setRunning] = useState(false);
  const [density, setDensity] = useState("Medium");
  const [ambBusy, setAmbBusy] = useState(false); // ambulance episode in flight
  const [metrics, setMetrics] = useState({
    fixed: { cleared: 0, avgWait: 0, ambDelay: null },
    smart: { cleared: 0, avgWait: 0, ambDelay: null },
  });

  const sim = useRef(newSim());
  const fixedCanvas = useRef(null);
  const smartCanvas = useRef(null);

  // Mirror UI state into refs so the rAF loop reads fresh values without re-subscribing.
  const runningRef = useRef(running);
  const densityRef = useRef(density);
  const ambBusyRef = useRef(ambBusy);
  useEffect(() => void (runningRef.current = running), [running]);
  useEffect(() => void (densityRef.current = density), [density]);
  useEffect(() => void (ambBusyRef.current = ambBusy), [ambBusy]);

  // ---- Controls ----------------------------------------------------------
  const deployAmbulance = useCallback(() => {
    if (ambBusy) return;
    const appr = APPROACHES[rand(4)]; // one random lane, same on both sides
    sim.current.amb = { appr, spawnTime: sim.current.time, fixedDelay: null, smartDelay: null };
    spawnBoth(sim.current, appr, true);
    setAmbBusy(true);
    if (!runningRef.current) setRunning(true); // auto-start so the demo plays
  }, [ambBusy]);

  const resetSim = useCallback(() => {
    sim.current = newSim();
    setAmbBusy(false);
    setMetrics({
      fixed: { cleared: 0, avgWait: 0, ambDelay: null },
      smart: { cleared: 0, avgWait: 0, ambDelay: null },
    });
  }, []);

  // ---- Main loop ---------------------------------------------------------
  useEffect(() => {
    let raf;
    let metricsTimer = 0;

    const step = (dt) => {
      const s = sim.current;
      s.time += dt;

      // Identical spawn stream for both sides.
      s.spawnAcc += dt;
      const interval = 1 / DENSITY[densityRef.current];
      while (s.spawnAcc >= interval) {
        s.spawnAcc -= interval;
        const appr = APPROACHES[rand(4)];
        if (hasRoomToSpawn(s.fixed, appr) && hasRoomToSpawn(s.smart, appr)) {
          spawnBoth(s, appr);
        }
      }

      // Which axis (if any) does the smart side's FSM need to protect?
      const ambCar = s.smart.cars.find((c) => c.emergency && !c.clearedBox);
      const emergencyAxis = ambCar ? AXIS[ambCar.appr] : null;

      stepFixed(s.fixed, dt);
      stepSmart(s.smart, dt, emergencyAxis);
      moveCars(s.fixed, dt);
      moveCars(s.smart, dt);
      trackAmbulance(s);

      // Close out the ambulance episode once BOTH sides have cleared the box.
      if (s.amb && s.amb.fixedDelay != null && s.amb.smartDelay != null && ambBusyRef.current) {
        ambBusyRef.current = false;
        setAmbBusy(false);
      }
    };

    const loop = (t) => {
      const s = sim.current;
      if (!s.lastT) s.lastT = t;
      const dt = Math.min((t - s.lastT) / 1000, 0.045); // clamp big frame gaps
      s.lastT = t;

      if (runningRef.current) step(dt);

      drawIntersection(fixedCanvas.current, s.fixed, t, "fixed");
      drawIntersection(smartCanvas.current, s.smart, t, "smart");

      // Throttle the React metrics update to ~6 Hz.
      metricsTimer += dt;
      if (metricsTimer >= 0.16) {
        metricsTimer = 0;
        const pack = (it, delay) => ({
          cleared: it.cleared,
          avgWait: it.cleared ? it.sumWait / it.cleared : 0,
          ambDelay: delay,
        });
        setMetrics({
          fixed: pack(s.fixed, s.amb ? s.amb.fixedDelay : null),
          smart: pack(s.smart, s.amb ? s.amb.smartDelay : null),
        });
      }
      raf = requestAnimationFrame(loop);
    };

    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---- Render ------------------------------------------------------------
  const waitDelta =
    metrics.fixed.avgWait > 0
      ? Math.round((1 - metrics.smart.avgWait / metrics.fixed.avgWait) * 100)
      : 0;

  return (
    <div style={S.shell}>
      <style>{KEYFRAMES}</style>

      {/* Header */}
      <header style={S.header}>
        <div style={S.brandRow}>
          <span style={S.tiMark}>TI</span>
          <div>
            <h1 style={S.title}>Smart Junction System</h1>
            <p style={S.subtitle}>Edge-AI traffic controller · design-thinking prototype</p>
          </div>
        </div>
        <div style={S.statusPill(running)}>
          <span style={S.dot(running)} />
          {running ? "RUNNING" : "PAUSED"}
        </div>
      </header>

      {/* Control bar */}
      <section style={S.controls}>
        <button style={S.primaryBtn(running)} onClick={() => setRunning((r) => !r)}>
          {running ? "❚❚  Pause" : "▶  Start"}
        </button>

        <div style={S.densityWrap}>
          <span style={S.ctrlLabel}>Traffic density</span>
          <div style={S.segmented}>
            {Object.keys(DENSITY).map((d) => (
              <button
                key={d}
                onClick={() => setDensity(d)}
                style={S.segBtn(density === d)}
              >
                {d}
              </button>
            ))}
          </div>
        </div>

        <button style={S.ambBtn(ambBusy)} onClick={deployAmbulance} disabled={ambBusy}>
          🚑 {ambBusy ? "Ambulance en route…" : "Deploy ambulance"}
        </button>

        <button style={S.ghostBtn} onClick={resetSim}>
          ↺ Reset
        </button>
      </section>

      {/* Side-by-side intersections */}
      <section style={S.arena} className="sj-arena">
        <Panel
          tag="BASELINE"
          tagColor="#8a93a6"
          name="Traditional Fixed-Timer"
          blurb="Rigid 5s round-robin. Empty lanes still burn full green; the ambulance waits its turn."
          canvasRef={fixedCanvas}
          m={metrics.fixed}
        />
        <Panel
          tag="EDGE-AI"
          tagColor="#29d17a"
          name="Smart Junction"
          blurb="RL policy clears the densest lane first; an FSM guardrail seizes a lane for the ambulance."
          canvasRef={smartCanvas}
          m={metrics.smart}
          highlight
        />
      </section>

      {/* Metrics dashboard */}
      <section style={S.dash}>
        <Metric
          label="Vehicles cleared"
          fixed={metrics.fixed.cleared}
          smart={metrics.smart.cleared}
          fmt={(v) => v}
          higherIsBetter
        />
        <Metric
          label="Avg wait time"
          fixed={metrics.fixed.avgWait}
          smart={metrics.smart.avgWait}
          fmt={(v) => v.toFixed(1) + "s"}
        />
        <Metric
          label="Emergency delay"
          fixed={metrics.fixed.ambDelay}
          smart={metrics.smart.ambDelay}
          fmt={(v) => (v == null ? "—" : v.toFixed(1) + "s")}
        />
        <div style={S.verdict}>
          <span style={S.verdictLabel}>Smart vs. baseline</span>
          <span style={S.verdictValue(waitDelta)}>
            {waitDelta > 0 ? `${waitDelta}% less waiting` : "gathering data…"}
          </span>
        </div>
      </section>

      <footer style={S.footer}>
        Same vehicle stream is fed to both junctions for a fair comparison · prototype, not to scale.
      </footer>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------
function Panel({ tag, tagColor, name, blurb, canvasRef, m, highlight }) {
  return (
    <div style={S.panel(highlight)}>
      <div style={S.panelHead}>
        <span style={S.panelTag(tagColor)}>{tag}</span>
        <h2 style={S.panelName}>{name}</h2>
      </div>
      <p style={S.panelBlurb}>{blurb}</p>
      <div style={S.canvasFrame}>
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "auto", display: "block", borderRadius: 10 }}
        />
      </div>
      <div style={S.miniRow}>
        <Mini label="cleared" value={m.cleared} />
        <Mini label="avg wait" value={m.avgWait.toFixed(1) + "s"} />
        <Mini label="amb delay" value={m.ambDelay == null ? "—" : m.ambDelay.toFixed(1) + "s"} />
      </div>
    </div>
  );
}

function Mini({ label, value }) {
  return (
    <div style={S.mini}>
      <div style={S.miniValue}>{value}</div>
      <div style={S.miniLabel}>{label}</div>
    </div>
  );
}

function Metric({ label, fixed, smart, fmt, higherIsBetter }) {
  // Decide which side "wins" for the subtle accent.
  let smartWins = null;
  if (fixed != null && smart != null && fixed !== smart) {
    smartWins = higherIsBetter ? smart > fixed : smart < fixed;
  }
  return (
    <div style={S.metricCard}>
      <div style={S.metricLabel}>{label}</div>
      <div style={S.metricRow}>
        <div style={S.metricCol}>
          <span style={S.metricVal("#aeb6c4")}>{fmt(fixed)}</span>
          <span style={S.metricTag}>Fixed</span>
        </div>
        <div style={S.metricDivider} />
        <div style={S.metricCol}>
          <span style={S.metricVal(smartWins ? "#29d17a" : "#e8ecf3")}>{fmt(smart)}</span>
          <span style={S.metricTag}>Smart</span>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Canvas drawing
// ---------------------------------------------------------------------------
function drawIntersection(canvas, it, t, kind) {
  if (!canvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== CANVAS * dpr) {
    canvas.width = CANVAS * dpr;
    canvas.height = CANVAS * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, CANVAS, CANVAS);

  // Backdrop
  ctx.fillStyle = "#11151c";
  ctx.fillRect(0, 0, CANVAS, CANVAS);

  // Roads
  ctx.fillStyle = "#262c36";
  ctx.fillRect(C - ROAD / 2, 0, ROAD, CANVAS); // vertical road
  ctx.fillRect(0, C - ROAD / 2, CANVAS, ROAD); // horizontal road
  ctx.fillStyle = "#2c333f"; // center box
  ctx.fillRect(C - ROAD / 2, C - ROAD / 2, ROAD, ROAD);

  // Dashed lane centerlines (broken at the box)
  ctx.strokeStyle = "#5d6470";
  ctx.lineWidth = 2;
  ctx.setLineDash([10, 12]);
  ctx.beginPath();
  ctx.moveTo(C, 0);
  ctx.lineTo(C, C - ROAD / 2);
  ctx.moveTo(C, C + ROAD / 2);
  ctx.lineTo(C, CANVAS);
  ctx.moveTo(0, C);
  ctx.lineTo(C - ROAD / 2, C);
  ctx.moveTo(C + ROAD / 2, C);
  ctx.lineTo(CANVAS, C);
  ctx.stroke();
  ctx.setLineDash([]);

  // Stop lines
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  const sl = 4;
  ctx.fillRect(C + 1, C - STOP_BACK - sl, ROAD / 2 - 1, sl); // N stop
  ctx.fillRect(C - ROAD / 2, C + STOP_BACK, ROAD / 2 - 1, sl); // S stop
  ctx.fillRect(C - STOP_BACK - sl, C - ROAD / 2, sl, ROAD / 2 - 1); // W stop
  ctx.fillRect(C + STOP_BACK, C + 1, sl, ROAD / 2 - 1); // E stop

  // Direction labels
  ctx.fillStyle = "#465060";
  ctx.font = "600 13px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("N", C, 14);
  ctx.fillText("S", C, CANVAS - 12);
  ctx.fillText("W", 12, C);
  ctx.fillText("E", CANVAS - 12, C);

  // Traffic lights at each approach
  for (const appr of APPROACHES) drawLight(ctx, it, appr, t);

  // Vehicles
  for (const car of it.cars) drawCar(ctx, car, t);

  ctx.restore();
}

function drawLight(ctx, it, appr, t) {
  const green = isGreen(it, appr);
  const amber = it.allRedLeft > 0 && (it.phase === AXIS[appr] || it.pendingPhase === AXIS[appr]);
  const color = green ? "#29d17a" : amber ? "#ffcf3a" : "#ff4d4d";

  // Place the lamp just outside the box, on the right of the approaching lane.
  const off = STOP_BACK + 12;
  const pos = {
    N: { x: C + ROAD / 2 - 9, y: C - off },
    S: { x: C - ROAD / 2 + 9, y: C + off },
    W: { x: C - off, y: C - ROAD / 2 + 9 },
    E: { x: C + off, y: C + ROAD / 2 - 9 },
  }[appr];

  ctx.beginPath();
  ctx.arc(pos.x, pos.y, 6, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = green ? 12 : 6;
  ctx.fill();
  ctx.shadowBlur = 0;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawCar(ctx, car, t) {
  const { x, y } = project[car.appr](car.s);
  const vert = isVertical(car.appr);
  const w = vert ? CAR_W : CAR_L;
  const h = vert ? CAR_L : CAR_W;

  if (car.emergency) {
    // Flashing emergency outline
    const flash = Math.sin(t / 90) > 0;
    ctx.save();
    ctx.shadowColor = flash ? "#ff3b3b" : "#3b7bff";
    ctx.shadowBlur = 16;
    roundRect(ctx, x - w / 2, y - h / 2, w, h, 5);
    ctx.fillStyle = "#f4f6fa";
    ctx.fill();
    ctx.shadowBlur = 0;
    // Red cross
    ctx.fillStyle = "#e03131";
    const t1 = Math.min(w, h) * 0.5;
    ctx.fillRect(x - t1 / 6, y - t1 / 2, t1 / 3, t1); // vertical bar
    ctx.fillRect(x - t1 / 2, y - t1 / 6, t1, t1 / 3); // horizontal bar
    // Roof light bar
    ctx.fillStyle = flash ? "#ff3b3b" : "#3b7bff";
    if (vert) ctx.fillRect(x - w / 2, y - 2, w, 4);
    else ctx.fillRect(x - 2, y - h / 2, 4, h);
    ctx.restore();
    return;
  }

  roundRect(ctx, x - w / 2, y - h / 2, w, h, 4);
  ctx.fillStyle = car.color;
  ctx.fill();
  // windshield hint
  ctx.fillStyle = "rgba(255,255,255,0.18)";
  if (vert) ctx.fillRect(x - w / 2 + 2, y - h / 2 + 4, w - 4, 5);
  else ctx.fillRect(x - w / 2 + 4, y - h / 2 + 2, 5, h - 4);
}

// ---------------------------------------------------------------------------
// Styles (inline objects — zero external CSS / Tailwind dependency)
// ---------------------------------------------------------------------------
const FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
const MONO = 'ui-monospace, SFMono-Regular, Menlo, "Roboto Mono", monospace';

const KEYFRAMES = `
@keyframes sj-pulse { 0%,100%{opacity:1} 50%{opacity:.35} }
@media (max-width: 820px){ .sj-arena{ grid-template-columns: 1fr !important; } }
`;

const S = {
  shell: {
    fontFamily: FONT,
    color: "#e8ecf3",
    background: "radial-gradient(1200px 600px at 50% -10%, #1a2230 0%, #0c0f14 55%)",
    minHeight: "100vh",
    padding: "20px clamp(12px, 4vw, 40px) 36px",
    boxSizing: "border-box",
  },
  header: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 16,
    flexWrap: "wrap",
  },
  brandRow: { display: "flex", alignItems: "center", gap: 14 },
  tiMark: {
    fontFamily: MONO,
    fontWeight: 700,
    fontSize: 18,
    letterSpacing: 1,
    color: "#fff",
    background: "#cc0000",
    borderRadius: 8,
    padding: "8px 11px",
    lineHeight: 1,
  },
  title: { margin: 0, fontSize: "clamp(20px, 3vw, 28px)", fontWeight: 700, letterSpacing: -0.3 },
  subtitle: { margin: "3px 0 0", fontSize: 13, color: "#8a93a6", letterSpacing: 0.2 },
  statusPill: (on) => ({
    display: "inline-flex",
    alignItems: "center",
    gap: 8,
    fontFamily: MONO,
    fontSize: 12,
    fontWeight: 600,
    letterSpacing: 1,
    padding: "7px 13px",
    borderRadius: 999,
    color: on ? "#29d17a" : "#8a93a6",
    border: `1px solid ${on ? "rgba(41,209,122,.35)" : "rgba(138,147,166,.3)"}`,
    background: on ? "rgba(41,209,122,.08)" : "rgba(138,147,166,.06)",
  }),
  dot: (on) => ({
    width: 8,
    height: 8,
    borderRadius: "50%",
    background: on ? "#29d17a" : "#8a93a6",
    animation: on ? "sj-pulse 1.4s ease-in-out infinite" : "none",
  }),

  controls: {
    display: "flex",
    alignItems: "center",
    gap: 14,
    flexWrap: "wrap",
    margin: "22px 0 18px",
    padding: 14,
    background: "rgba(255,255,255,0.03)",
    border: "1px solid rgba(255,255,255,0.06)",
    borderRadius: 14,
  },
  primaryBtn: (on) => ({
    fontFamily: FONT,
    fontWeight: 600,
    fontSize: 14,
    color: "#0c0f14",
    background: on ? "#ffcf3a" : "#29d17a",
    border: "none",
    borderRadius: 10,
    padding: "11px 20px",
    cursor: "pointer",
    minWidth: 110,
  }),
  densityWrap: { display: "flex", flexDirection: "column", gap: 6 },
  ctrlLabel: { fontSize: 11, color: "#8a93a6", letterSpacing: 0.5, textTransform: "uppercase" },
  segmented: {
    display: "inline-flex",
    background: "rgba(255,255,255,0.05)",
    borderRadius: 10,
    padding: 3,
    gap: 3,
  },
  segBtn: (active) => ({
    fontFamily: FONT,
    fontSize: 13,
    fontWeight: 600,
    color: active ? "#0c0f14" : "#aeb6c4",
    background: active ? "#5BC0EB" : "transparent",
    border: "none",
    borderRadius: 8,
    padding: "7px 14px",
    cursor: "pointer",
  }),
  ambBtn: (busy) => ({
    fontFamily: FONT,
    fontWeight: 600,
    fontSize: 14,
    color: busy ? "#8a93a6" : "#fff",
    background: busy ? "rgba(204,0,0,0.18)" : "#cc0000",
    border: `1px solid ${busy ? "rgba(204,0,0,0.3)" : "transparent"}`,
    borderRadius: 10,
    padding: "11px 18px",
    cursor: busy ? "default" : "pointer",
    marginLeft: "auto",
  }),
  ghostBtn: {
    fontFamily: FONT,
    fontWeight: 600,
    fontSize: 14,
    color: "#aeb6c4",
    background: "transparent",
    border: "1px solid rgba(255,255,255,0.12)",
    borderRadius: 10,
    padding: "11px 16px",
    cursor: "pointer",
  },

  arena: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: 18,
  },
  panel: (hl) => ({
    background: "rgba(255,255,255,0.025)",
    border: `1px solid ${hl ? "rgba(41,209,122,0.32)" : "rgba(255,255,255,0.07)"}`,
    borderRadius: 16,
    padding: 16,
    boxShadow: hl ? "0 0 0 1px rgba(41,209,122,0.08), 0 12px 40px -20px rgba(41,209,122,0.5)" : "none",
  }),
  panelHead: { display: "flex", alignItems: "center", gap: 10 },
  panelTag: (c) => ({
    fontFamily: MONO,
    fontSize: 10,
    fontWeight: 700,
    letterSpacing: 1.2,
    color: c,
    border: `1px solid ${c}`,
    borderRadius: 6,
    padding: "3px 7px",
  }),
  panelName: { margin: 0, fontSize: 17, fontWeight: 700 },
  panelBlurb: { margin: "9px 0 13px", fontSize: 12.5, lineHeight: 1.45, color: "#8a93a6", minHeight: 36 },
  canvasFrame: {
    borderRadius: 12,
    overflow: "hidden",
    border: "1px solid rgba(255,255,255,0.06)",
    background: "#11151c",
  },
  miniRow: { display: "flex", gap: 10, marginTop: 14 },
  mini: {
    flex: 1,
    background: "rgba(255,255,255,0.03)",
    borderRadius: 10,
    padding: "10px 12px",
    textAlign: "center",
  },
  miniValue: { fontFamily: MONO, fontSize: 18, fontWeight: 700, color: "#e8ecf3" },
  miniLabel: { fontSize: 10.5, color: "#8a93a6", marginTop: 3, letterSpacing: 0.4 },

  dash: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
    gap: 14,
    marginTop: 20,
  },
  metricCard: {
    background: "rgba(255,255,255,0.03)",
    border: "1px solid rgba(255,255,255,0.07)",
    borderRadius: 14,
    padding: "14px 16px",
  },
  metricLabel: { fontSize: 11.5, color: "#8a93a6", letterSpacing: 0.5, textTransform: "uppercase" },
  metricRow: { display: "flex", alignItems: "center", marginTop: 12 },
  metricCol: { flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 3 },
  metricVal: (c) => ({ fontFamily: MONO, fontSize: 26, fontWeight: 700, color: c }),
  metricTag: { fontSize: 10.5, color: "#6c7686", letterSpacing: 0.5, textTransform: "uppercase" },
  metricDivider: { width: 1, alignSelf: "stretch", background: "rgba(255,255,255,0.08)" },

  verdict: {
    background: "linear-gradient(135deg, rgba(41,209,122,0.12), rgba(91,192,235,0.08))",
    border: "1px solid rgba(41,209,122,0.25)",
    borderRadius: 14,
    padding: "14px 16px",
    display: "flex",
    flexDirection: "column",
    justifyContent: "center",
    gap: 6,
  },
  verdictLabel: { fontSize: 11.5, color: "#8a93a6", letterSpacing: 0.5, textTransform: "uppercase" },
  verdictValue: (d) => ({
    fontFamily: MONO,
    fontSize: 20,
    fontWeight: 700,
    color: d > 0 ? "#29d17a" : "#8a93a6",
  }),

  footer: { marginTop: 22, fontSize: 11.5, color: "#5c6470", textAlign: "center", letterSpacing: 0.3 },
};
