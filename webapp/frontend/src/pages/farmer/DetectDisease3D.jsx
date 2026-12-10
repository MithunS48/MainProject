import { useState, useCallback, useRef, Suspense } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float, Stars } from "@react-three/drei";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import * as THREE from "three";
import {
  UploadCloud, Image as ImageIcon, X, RefreshCcw, ScanLine, Cpu, Layers,
  Sparkles, BrainCircuit, ClipboardCheck, CheckCircle2, AlertTriangle,
  Fish, Clock, ChevronRight, Camera, CameraOff, Images, Loader2,
  ChevronDown, ChevronUp,
} from "lucide-react";
import toast from "react-hot-toast";
import { predictImage } from "../../api/endpoints";
import { getDiseaseInfo } from "../../utils/diseaseInfo";
import { formatDateTime } from "../../utils/format";

// ─── Constants ────────────────────────────────────────────────────────────────
const MAX_SIZE    = 10 * 1024 * 1024;
const MAX_FILES   = 10;
const ACCEPTED    = { "image/jpeg": [".jpg", ".jpeg"], "image/png": [".png"] };

const STAGES = [
  { key: "preprocess",           label: "Preparing image",                   icon: ImageIcon,      minMs: 500, color: "#00d4ff" },
  { key: "mobilenet_extraction", label: "Extracting MobileNetV2 features",   icon: Cpu,            minMs: 700, color: "#00ff88" },
  { key: "convnext_extraction",  label: "Extracting ConvNeXt features",      icon: Layers,         minMs: 700, color: "#a855f7" },
  { key: "feature_fusion",       label: "Fusing feature vectors (2048-d)",   icon: Sparkles,       minMs: 500, color: "#ff6b35" },
  { key: "svm_inference",        label: "Running Polynomial SVM classifier", icon: BrainCircuit,   minMs: 600, color: "#ffd60a" },
  { key: "diagnosis",            label: "Generating diagnosis",              icon: ClipboardCheck, minMs: 400, color: "#00d4ff" },
];

// ─── Item status shape ────────────────────────────────────────────────────────
// { id, file, preview, status: "pending"|"analyzing"|"done"|"error", result, error }

// ─── 3D Background ────────────────────────────────────────────────────────────
function PipelineNode3D({ position, color, active, done, index }) {
  const mesh = useRef();
  useFrame((state) => {
    const t = state.clock.elapsedTime;
    mesh.current.rotation.y = t * 0.5 + index;
    mesh.current.rotation.x = Math.sin(t * 0.3 + index) * 0.2;
    mesh.current.scale.setScalar(active ? 1.4 + Math.sin(t * 3) * 0.1 : done ? 1.1 : 0.8);
  });
  return (
    <Float speed={1.5} floatIntensity={0.4}>
      <mesh ref={mesh} position={position}>
        <octahedronGeometry args={[0.25, 0]} />
        <meshStandardMaterial
          color={color} emissive={color}
          emissiveIntensity={active ? 1.2 : done ? 0.6 : 0.15}
          roughness={0.1} metalness={0.9}
        />
      </mesh>
    </Float>
  );
}

function NodeConnector({ from, to, active }) {
  const points = [new THREE.Vector3(...from), new THREE.Vector3(...to)];
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  return (
    <line geometry={geometry}>
      <lineBasicMaterial color={active ? "#00d4ff" : "#0a2a4a"} opacity={active ? 0.8 : 0.3} transparent />
    </line>
  );
}

function ParticleRing({ active }) {
  const ref = useRef();
  const positions = useRef(
    new Float32Array(
      Array.from({ length: 120 }, (_, i) => {
        const angle = (i / 120) * Math.PI * 2;
        const r = 3.5 + Math.random() * 0.5;
        return [Math.cos(angle) * r, Math.sin(angle) * r, (Math.random() - 0.5) * 0.5];
      }).flat()
    )
  ).current;
  useFrame((state) => {
    if (ref.current) {
      ref.current.rotation.z = state.clock.elapsedTime * 0.1;
      ref.current.rotation.x = Math.sin(state.clock.elapsedTime * 0.05) * 0.2;
    }
  });
  return (
    <points ref={ref}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <pointsMaterial color={active ? "#00d4ff" : "#0a3a5a"} size={0.05} transparent opacity={active ? 0.8 : 0.3} sizeAttenuation />
    </points>
  );
}

function DetectCanvas({ currentStage }) {
  const nodePositions = [
    [-5, 1.5, -2], [-2.5, -1, -2], [0, 1.5, -2],
    [2.5, -1, -2], [5, 1.5, -2],  [0, -3, -2],
  ];
  return (
    <Canvas camera={{ position: [0, 0, 8], fov: 55 }} dpr={[1, 1.5]} gl={{ alpha: true }} style={{ pointerEvents: "none" }}>
      <Suspense fallback={null}>
        <ambientLight intensity={0.3} color="#0077b6" />
        <pointLight position={[0, 5, 3]} intensity={1.5} color="#00d4ff" />
        <Stars radius={60} depth={30} count={400} factor={2} fade />
        <ParticleRing active={currentStage >= 0} />
        {nodePositions.map((pos, i) => (
          <PipelineNode3D key={i} position={pos} color={STAGES[i]?.color || "#00d4ff"}
            active={i === currentStage} done={i < currentStage} index={i} />
        ))}
        {nodePositions.slice(0, -1).map((pos, i) => (
          <NodeConnector key={i} from={pos} to={nodePositions[i + 1]} active={i < currentStage} />
        ))}
      </Suspense>
    </Canvas>
  );
}

// ─── Camera Capture ───────────────────────────────────────────────────────────
function CameraCapture({ onCapture, onClose }) {
  const videoRef  = useRef(null);
  const streamRef = useRef(null);
  const [ready, setReady]       = useState(false);
  const [facing, setFacing]     = useState("environment");
  const [cameraErr, setCameraErr] = useState("");

  const startCamera = useCallback(async (facingMode) => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    setCameraErr("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => setReady(true);
      }
    } catch (err) {
      setCameraErr(
        err.name === "NotAllowedError" ? "Camera permission denied. Please allow camera access in your browser settings."
        : err.name === "NotFoundError"  ? "No camera found on this device."
        : `Camera error: ${err.message}`
      );
    }
  }, []);

  const startedRef = useRef(false);
  if (!startedRef.current) { startedRef.current = true; startCamera(facing); }

  const flipCamera = () => {
    const next = facing === "environment" ? "user" : "environment";
    setFacing(next); setReady(false); startCamera(next);
  };

  const capture = () => {
    if (!videoRef.current || !ready) return;
    const canvas = document.createElement("canvas");
    canvas.width  = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    canvas.getContext("2d").drawImage(videoRef.current, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `capture_${Date.now()}.jpg`, { type: "image/jpeg" });
      streamRef.current?.getTracks().forEach((t) => t.stop());
      onCapture(file, URL.createObjectURL(blob));
    }, "image/jpeg", 0.92);
  };

  const close = () => { streamRef.current?.getTracks().forEach((t) => t.stop()); onClose(); };

  return (
    <motion.div initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.96 }}
      className="rounded-3xl border border-sky-200 bg-white/95 overflow-hidden shadow-xl"
    >
      {cameraErr ? (
        <div className="p-8 text-center space-y-3">
          <CameraOff className="w-12 h-12 text-slate-300 mx-auto" />
          <p className="text-sm text-red-600">{cameraErr}</p>
          <button onClick={close} className="text-sm text-sky-600 underline">Close</button>
        </div>
      ) : (
        <>
          <div className="relative bg-black">
            <video ref={videoRef} autoPlay playsInline muted className="w-full max-h-72 object-cover" />
            {!ready && (
              <div className="absolute inset-0 flex items-center justify-center bg-slate-900/60">
                <div className="w-8 h-8 border-2 border-sky-400/40 border-t-sky-400 rounded-full animate-spin" />
              </div>
            )}
            <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
              <div className="w-48 h-48 border-2 border-white/40 rounded-2xl" />
            </div>
            <button onClick={close} className="absolute top-3 right-3 w-8 h-8 rounded-full bg-black/50 text-white flex items-center justify-center hover:bg-black/70">
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="p-4 flex items-center gap-3">
            <button onClick={flipCamera} title="Flip camera" className="p-2.5 rounded-xl border border-slate-200 text-slate-500 hover:bg-sky-50 transition-colors">
              <RefreshCcw className="w-4 h-4" />
            </button>
            <button onClick={capture} disabled={!ready}
              className="flex-1 py-3 rounded-xl bg-gradient-to-r from-sky-500 to-blue-600 text-white font-semibold text-sm hover:from-sky-400 hover:to-blue-500 disabled:opacity-40 transition-all flex items-center justify-center gap-2"
            >
              <Camera className="w-4 h-4" /> Capture Photo
            </button>
          </div>
          <p className="text-center text-xs text-slate-400 pb-3 px-4">
            Position the fish inside the guide box. Use the rear camera for best results.
          </p>
        </>
      )}
    </motion.div>
  );
}

// ─── Main Page ────────────────────────────────────────────────────────────────
let _idCounter = 0;
const makeId = () => `img_${++_idCounter}_${Date.now()}`;

export default function DetectDisease3D() {
  // Queue: array of item objects
  const [queue, setQueue]         = useState([]);   // { id, file, preview, status, result, error }
  const [analyzing, setAnalyzing] = useState(false);
  const [currentStage, setCurrentStage] = useState(-1);
  const [showCamera, setShowCamera]     = useState(false);
  // Which result card is expanded (id)
  const [expanded, setExpanded]   = useState(null);

  const timers = useRef([]);

  // ── helpers ──────────────────────────────────────────────────────────────
  const updateItem = (id, patch) =>
    setQueue((prev) => prev.map((it) => (it.id === id ? { ...it, ...patch } : it)));

  const clearAll = () => {
    timers.current.forEach(clearTimeout);
    timers.current = [];
    setQueue([]);
    setAnalyzing(false);
    setCurrentStage(-1);
    setShowCamera(false);
    setExpanded(null);
  };

  const removeItem = (id) => setQueue((prev) => prev.filter((it) => it.id !== id));

  // ── drop / add ───────────────────────────────────────────────────────────
  const onDrop = useCallback((accepted, rejected) => {
    if (rejected?.length) {
      const first = rejected[0];
      const msg = first.errors?.[0]?.code === "file-too-large"
        ? "One or more files exceed 10 MB."
        : "Only JPG and PNG files are supported.";
      toast.error(msg);
    }
    if (!accepted.length) return;

    setQueue((prev) => {
      const remaining = MAX_FILES - prev.length;
      if (remaining <= 0) { toast.error(`Maximum ${MAX_FILES} images allowed at once.`); return prev; }
      const toAdd = accepted.slice(0, remaining);
      if (accepted.length > remaining) toast(`Only the first ${remaining} image(s) were added (${MAX_FILES} max).`);
      const newItems = toAdd.map((f) => ({
        id: makeId(),
        file: f,
        preview: URL.createObjectURL(f),
        status: "pending",
        result: null,
        error: "",
      }));
      return [...prev, ...newItems];
    });
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED,
    maxSize: MAX_SIZE,
    multiple: true,
    disabled: analyzing,
  });

  const handleCameraCapture = (capturedFile, blobUrl) => {
    setQueue((prev) => {
      if (prev.length >= MAX_FILES) { toast.error(`Maximum ${MAX_FILES} images.`); return prev; }
      return [...prev, { id: makeId(), file: capturedFile, preview: blobUrl, status: "pending", result: null, error: "" }];
    });
    setShowCamera(false);
  };

  // ── stage animation for a single item ────────────────────────────────────
  const runStageAnimation = () =>
    new Promise((resolve) => {
      let elapsed = 0;
      STAGES.forEach((s, i) => {
        const t = setTimeout(() => setCurrentStage(i), elapsed);
        timers.current.push(t);
        elapsed += s.minMs;
      });
      timers.current.push(setTimeout(resolve, elapsed));
    });

  // ── run all pending items sequentially ───────────────────────────────────
  const handleAnalyzeAll = async () => {
    const pending = queue.filter((it) => it.status === "pending");
    if (!pending.length) return;

    setAnalyzing(true);
    setExpanded(null);

    for (const item of pending) {
      updateItem(item.id, { status: "analyzing", error: "" });
      setCurrentStage(0);

      const formData = new FormData();
      formData.append("file", item.file);

      try {
        const [res] = await Promise.all([predictImage(formData), runStageAnimation()]);
        setCurrentStage(STAGES.length);
        updateItem(item.id, { status: "done", result: res.data });
      } catch (err) {
        const detail = err.response?.data?.detail;
        const msg = typeof detail === "object" ? detail.message : (detail || "Analysis failed.");
        updateItem(item.id, { status: "error", error: msg });
        toast.error(`Failed: ${item.file.name}`);
      }

      // small pause between items
      await new Promise((r) => setTimeout(r, 300));
    }

    setCurrentStage(-1);
    setAnalyzing(false);
    // auto-expand first result
    setExpanded((prev) => prev ?? queue.find((it) => it.status === "done")?.id ?? null);
  };

  // ── derived ───────────────────────────────────────────────────────────────
  const pendingCount  = queue.filter((it) => it.status === "pending").length;
  const doneCount     = queue.filter((it) => it.status === "done").length;
  const errorCount    = queue.filter((it) => it.status === "error").length;
  const analyzingItem = queue.find((it) => it.status === "analyzing");
  const hasResults    = doneCount > 0 || errorCount > 0;
  const allDone       = queue.length > 0 && queue.every((it) => it.status === "done" || it.status === "error");

  return (
    <div className="relative min-h-[calc(100vh-4rem)] bg-[#e8f4fd]">
      {/* 3D background */}
      <div className="fixed inset-0 pointer-events-none z-0 opacity-70">
        <DetectCanvas currentStage={currentStage} />
      </div>

      <div className="relative z-10 max-w-5xl mx-auto px-4 py-6 space-y-6">

        {/* ── Header ── */}
        <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }}>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-800 flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-sky-500 to-blue-600 flex items-center justify-center shadow-lg shadow-sky-500/30">
              <Fish className="w-5 h-5 text-white" />
            </div>
            Detect Fish Disease
          </h1>
          <p className="text-slate-600 mt-2 text-sm">
            Upload up to <strong>{MAX_FILES} images</strong> at once. Our AI pipeline (MobileNetV2 + ConvNeXt + Polynomial SVM)
            analyses each image and returns an instant diagnosis.
          </p>
        </motion.div>

        {/* ── Drop zone (always visible unless actively analyzing) ── */}
        {!analyzing && (
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="space-y-4">
            <div
              {...getRootProps()}
              className={`rounded-3xl border-2 border-dashed transition-all p-8 sm:p-12 text-center cursor-pointer backdrop-blur-sm
                ${isDragActive
                  ? "border-cyan-400 bg-white/80 scale-[1.01]"
                  : "border-sky-300 bg-white/70 hover:border-sky-400 hover:bg-white/80"
                }`}
            >
              <input {...getInputProps()} />
              <motion.div
                animate={isDragActive ? { y: [-4, 4, -4] } : {}}
                transition={{ repeat: Infinity, duration: 1.2 }}
                className="w-14 h-14 mx-auto rounded-2xl bg-gradient-to-br from-sky-500 to-blue-600 flex items-center justify-center shadow-lg shadow-sky-500/30 mb-4"
              >
                <Images className="w-7 h-7 text-white" />
              </motion.div>
              <h3 className="text-lg font-semibold text-slate-800 mb-1">
                {isDragActive ? "Drop images here" : "Drag & drop fish images"}
              </h3>
              <p className="text-slate-500 text-sm mb-4">
                or click to browse — JPG / PNG, up to 10 MB each · max {MAX_FILES} images
              </p>
              <div className="flex items-center justify-center gap-3 flex-wrap">
                <span className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl border border-sky-200 text-sky-700 text-sm font-medium bg-white/80 hover:bg-sky-50 transition-colors">
                  <ImageIcon className="w-4 h-4" /> Browse Files
                </span>
                <button
                  type="button"
                  onClick={(e) => { e.stopPropagation(); setShowCamera(true); }}
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl border border-sky-200 bg-white text-sky-700 text-sm font-medium hover:bg-sky-50 transition-colors shadow-sm"
                >
                  <Camera className="w-4 h-4" /> Use Camera
                </button>
              </div>
            </div>

            <AnimatePresence>
              {showCamera && (
                <CameraCapture onCapture={handleCameraCapture} onClose={() => setShowCamera(false)} />
              )}
            </AnimatePresence>
          </motion.div>
        )}

        {/* ── Queue ── */}
        <AnimatePresence>
          {queue.length > 0 && (
            <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
              className="rounded-2xl border border-sky-200 bg-white/90 backdrop-blur-sm overflow-hidden"
            >
              {/* Queue header */}
              <div className="flex items-center justify-between px-5 py-4 border-b border-slate-100">
                <div className="flex items-center gap-3">
                  <Images className="w-5 h-5 text-sky-600" />
                  <span className="font-semibold text-slate-800">
                    {queue.length} image{queue.length !== 1 ? "s" : ""} selected
                  </span>
                  <div className="flex gap-2 text-xs">
                    {pendingCount  > 0 && <span className="px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">{pendingCount} pending</span>}
                    {analyzing     && analyzingItem && <span className="px-2 py-0.5 rounded-full bg-sky-100 text-sky-700 animate-pulse">1 analyzing…</span>}
                    {doneCount     > 0 && <span className="px-2 py-0.5 rounded-full bg-green-100 text-green-700">{doneCount} done</span>}
                    {errorCount    > 0 && <span className="px-2 py-0.5 rounded-full bg-red-100 text-red-600">{errorCount} failed</span>}
                  </div>
                </div>
                {!analyzing && (
                  <button onClick={clearAll} className="text-xs text-slate-400 hover:text-red-500 transition-colors">
                    Clear all
                  </button>
                )}
              </div>

              {/* Thumbnail grid */}
              <div className="p-4 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
                <AnimatePresence>
                  {queue.map((item) => (
                    <QueueThumbnail
                      key={item.id}
                      item={item}
                      onRemove={!analyzing ? () => removeItem(item.id) : null}
                      isActive={analyzingItem?.id === item.id}
                    />
                  ))}
                </AnimatePresence>

                {/* Add more slot */}
                {!analyzing && queue.length < MAX_FILES && (
                  <div {...getRootProps()} className="cursor-pointer">
                    <input {...getInputProps()} />
                    <motion.div
                      whileHover={{ scale: 1.03 }}
                      className="aspect-square rounded-xl border-2 border-dashed border-sky-200 flex flex-col items-center justify-center gap-1 text-sky-400 hover:border-sky-400 hover:bg-sky-50 transition-colors"
                    >
                      <UploadCloud className="w-5 h-5" />
                      <span className="text-xs font-medium">Add more</span>
                    </motion.div>
                  </div>
                )}
              </div>

              {/* Action bar */}
              <div className="px-5 py-4 border-t border-slate-100 flex items-center gap-3 flex-wrap">
                {!allDone && !analyzing && pendingCount > 0 && (
                  <button
                    onClick={handleAnalyzeAll}
                    className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl font-semibold text-sm bg-gradient-to-r from-sky-500 to-blue-600 text-white hover:from-sky-400 hover:to-blue-500 transition-all shadow-lg shadow-sky-500/25 hover:scale-105 active:scale-95"
                  >
                    <ScanLine className="w-4 h-4" />
                    Analyze {pendingCount} Image{pendingCount !== 1 ? "s" : ""}
                  </button>
                )}

                {analyzing && analyzingItem && (
                  <div className="flex items-center gap-3 flex-1">
                    <Loader2 className="w-4 h-4 text-sky-500 animate-spin shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="text-sm font-medium text-slate-800">
                        Analyzing {queue.findIndex((it) => it.id === analyzingItem.id) + 1} of {queue.length}
                      </div>
                      <div className="text-xs text-slate-500 truncate">{analyzingItem.file.name}</div>
                    </div>
                    {/* Mini stage progress bar */}
                    <div className="flex gap-1 shrink-0">
                      {STAGES.map((_, i) => (
                        <div
                          key={i}
                          className="w-2 h-2 rounded-full transition-all duration-300"
                          style={{
                            background: i < currentStage ? "#22c55e"
                              : i === currentStage ? "#0ea5e9"
                              : "#e2e8f0",
                          }}
                        />
                      ))}
                    </div>
                  </div>
                )}

                {allDone && !analyzing && (
                  <div className="flex items-center gap-3 flex-wrap">
                    <span className="text-sm font-semibold text-green-700 flex items-center gap-1.5">
                      <CheckCircle2 className="w-4 h-4" /> All done!
                    </span>
                    <button
                      onClick={clearAll}
                      className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl border border-sky-200 text-sky-700 text-sm font-medium bg-white hover:bg-sky-50 transition-colors"
                    >
                      <RefreshCcw className="w-4 h-4" /> Start over
                    </button>
                  </div>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* ── Detailed pipeline animation while analyzing ── */}
        {analyzing && analyzingItem && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="rounded-2xl border border-sky-200 bg-white/90 backdrop-blur-sm p-5"
          >
            <Pipeline3DAnimation currentStage={currentStage} fileName={analyzingItem.file.name} />
          </motion.div>
        )}

        {/* ── Results grid ── */}
        {hasResults && (
          <div className="space-y-4">
            <h2 className="font-extrabold text-slate-800 text-lg flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-sky-500" /> Results
            </h2>
            <div className="space-y-3">
              {queue.filter((it) => it.status === "done" || it.status === "error").map((item, idx) => (
                <ResultCard
                  key={item.id}
                  item={item}
                  index={idx}
                  expanded={expanded === item.id}
                  onToggle={() => setExpanded((prev) => (prev === item.id ? null : item.id))}
                />
              ))}
            </div>
          </div>
        )}

      </div>
    </div>
  );
}

// ─── Queue thumbnail ──────────────────────────────────────────────────────────
function QueueThumbnail({ item, onRemove, isActive }) {
  const statusIcon = {
    pending:   null,
    analyzing: <Loader2 className="w-4 h-4 text-sky-500 animate-spin" />,
    done:      <CheckCircle2 className="w-4 h-4 text-green-600" />,
    error:     <AlertTriangle className="w-4 h-4 text-red-500" />,
  }[item.status];

  const borderColor = {
    pending:   "border-slate-200",
    analyzing: "border-sky-400 shadow-sky-200 shadow-md",
    done:      "border-green-300",
    error:     "border-red-300",
  }[item.status];

  return (
    <motion.div
      layout
      initial={{ opacity: 0, scale: 0.8 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.8 }}
      className={`relative aspect-square rounded-xl border-2 overflow-hidden ${borderColor} ${isActive ? "ring-2 ring-sky-400 ring-offset-1" : ""}`}
    >
      <img src={item.preview} alt={item.file.name} className="w-full h-full object-cover" />

      {/* overlay for non-pending */}
      {item.status !== "pending" && (
        <div className="absolute inset-0 bg-black/20 flex items-center justify-center">
          <div className="bg-white rounded-full p-1.5 shadow">{statusIcon}</div>
        </div>
      )}

      {/* remove button */}
      {onRemove && item.status === "pending" && (
        <button
          onClick={(e) => { e.stopPropagation(); onRemove(); }}
          className="absolute top-1 right-1 w-6 h-6 rounded-full bg-red-500 text-white flex items-center justify-center hover:scale-110 transition-transform shadow"
        >
          <X className="w-3 h-3" />
        </button>
      )}

      {/* filename tooltip */}
      <div className="absolute bottom-0 left-0 right-0 bg-black/40 px-1.5 py-1 truncate text-[10px] text-white/90">
        {item.file.name}
      </div>
    </motion.div>
  );
}

// ─── Pipeline animation ───────────────────────────────────────────────────────
function Pipeline3DAnimation({ currentStage, fileName }) {
  return (
    <div>
      <h3 className="font-semibold text-slate-800 text-base mb-3 flex items-center gap-2">
        <Fish className="w-5 h-5 text-cyan-500 animate-pulse" />
        Analyzing <span className="text-sky-600 truncate max-w-[200px] inline-block align-bottom">{fileName}</span>
      </h3>
      <div className="space-y-2">
        {STAGES.map((s, i) => {
          const done   = i < currentStage;
          const active = i === currentStage;
          return (
            <motion.div
              key={s.key}
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.03 }}
              className={`flex items-center gap-3 rounded-xl px-3 py-2 transition-all ${active ? "bg-sky-50 border border-sky-200" : ""}`}
            >
              <div
                className="w-7 h-7 rounded-lg flex items-center justify-center shrink-0 transition-all"
                style={{
                  background: done ? "rgba(34,197,94,0.15)" : active ? `${s.color}25` : "rgba(241,245,249,1)",
                  color: done ? "#16a34a" : active ? s.color : "#94a3b8",
                  boxShadow: active ? `0 0 10px ${s.color}40` : "none",
                }}
              >
                {done ? <CheckCircle2 className="w-3.5 h-3.5" />
                  : active ? <s.icon className="w-3.5 h-3.5 animate-pulse" />
                  : <s.icon className="w-3.5 h-3.5" />}
              </div>
              <span className={`text-sm font-medium ${done ? "text-green-700" : active ? "text-slate-800" : "text-slate-500"}`}>
                {s.label}
              </span>
              {active && (
                <span className="ml-auto flex gap-1">
                  {[0, 1, 2].map((d) => (
                    <motion.span key={d} className="w-1.5 h-1.5 rounded-full"
                      style={{ background: s.color }}
                      animate={{ opacity: [0.2, 1, 0.2] }}
                      transition={{ repeat: Infinity, duration: 1, delay: d * 0.15 }}
                    />
                  ))}
                </span>
              )}
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}

// ─── Single result card (collapsible) ────────────────────────────────────────
function ResultCard({ item, index, expanded, onToggle }) {
  if (item.status === "error") {
    return (
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: index * 0.06 }}
        className="rounded-2xl border border-red-200 bg-red-50 px-5 py-4 flex items-start gap-3"
      >
        <AlertTriangle className="w-5 h-5 text-red-500 shrink-0 mt-0.5" />
        <div className="flex-1 min-w-0">
          <div className="text-sm font-semibold text-red-700 truncate">{item.file.name}</div>
          <div className="text-xs text-red-600 mt-0.5">{item.error}</div>
        </div>
      </motion.div>
    );
  }

  const { result } = item;
  const diseaseInfo  = getDiseaseInfo(result.predicted_class);
  const isHealthy    = diseaseInfo?.isHealthy;
  const accentColor  = isHealthy ? "#16a34a" : "#ea580c";
  const accentBorder = isHealthy ? "border-green-300" : "border-orange-300";
  const accentBg     = isHealthy ? "bg-green-50" : "bg-orange-50";

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.06 }}
      className={`rounded-2xl border ${accentBorder} bg-white/95 overflow-hidden`}
    >
      {/* Collapsed header — always visible */}
      <button
        onClick={onToggle}
        className="w-full flex items-center gap-4 px-5 py-4 hover:bg-slate-50 transition-colors text-left"
      >
        <img src={item.preview} alt="" className="w-12 h-12 rounded-xl object-cover shrink-0 border border-slate-100" />

        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="font-semibold text-slate-800">{diseaseInfo.name}</span>
            <span
              className={`text-xs font-bold px-2 py-0.5 rounded-full ${accentBg}`}
              style={{ color: accentColor }}
            >
              {result.confidence_pct}% confidence
            </span>
            {result.calibrated && (
              <span
                className="text-xs font-semibold px-2 py-0.5 rounded-full bg-sky-100 text-sky-700"
                title="Probabilities calibrated with Platt Scaling — more reliable than raw SVM scores"
              >
                calibrated ✓
              </span>
            )}
          </div>
          <div className="text-xs text-slate-500 mt-0.5 truncate">{item.file.name}</div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <div className="w-8 h-8 rounded-full flex items-center justify-center" style={{ background: `${accentColor}15`, color: accentColor }}>
            {isHealthy ? <CheckCircle2 className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
          </div>
          {expanded ? <ChevronUp className="w-4 h-4 text-slate-400" /> : <ChevronDown className="w-4 h-4 text-slate-400" />}
        </div>
      </button>

      {/* Expanded detail */}
      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25 }}
            className="overflow-hidden"
          >
            <div className="border-t border-slate-100 p-5 grid lg:grid-cols-3 gap-5">

              {/* Left: image + scores */}
              <div className="space-y-4">
                <img src={item.preview} alt="Fish" className="w-full h-44 object-cover rounded-xl shadow" />
                <div className="flex items-center gap-2 text-slate-500 text-xs">
                  <Clock className="w-3.5 h-3.5" />
                  {formatDateTime(result.created_at || new Date().toISOString())}
                </div>
                <div>
                  <div className="text-xs text-slate-400 uppercase tracking-wide font-semibold mb-2">Confidence Breakdown</div>
                  <div className="space-y-2">
                    {Object.entries(result.all_scores || {}).map(([cls, score]) => {
                      const info = getDiseaseInfo(cls);
                      const isSel = cls === result.predicted_class;
                      return (
                        <div key={cls}>
                          <div className="flex justify-between text-xs text-slate-600 mb-1">
                            <span>{info.shortName}</span>
                            <span>{(score * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-100 overflow-hidden">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: `${score * 100}%` }}
                              transition={{ duration: 0.7 }}
                              className="h-full rounded-full"
                              style={{ background: isSel ? accentColor : "#cbd5e1" }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Right: disease info */}
              <div className="lg:col-span-2 space-y-4">
                <div>
                  <h4 className="font-semibold text-slate-800 mb-1.5 flex items-center gap-2 text-sm">
                    <Sparkles className="w-4 h-4 text-sky-500" /> What This Means
                  </h4>
                  <p className="text-slate-700 text-sm leading-relaxed">{diseaseInfo.summary}</p>
                </div>

                {!isHealthy && diseaseInfo.symptoms?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-1.5 text-sm">Common Symptoms</h4>
                    <ul className="space-y-1">
                      {diseaseInfo.symptoms.slice(0, 3).map((s) => (
                        <li key={s} className="flex items-start gap-2 text-sm text-slate-700">
                          <ChevronRight className="w-4 h-4 shrink-0 mt-0.5" style={{ color: accentColor }} /> {s}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <div>
                  <h4 className="font-semibold text-slate-800 mb-1.5 text-sm">Recommended Next Steps</h4>
                  <ul className="space-y-1">
                    {diseaseInfo.management?.slice(0, isHealthy ? 3 : 4).map((s) => (
                      <li key={s} className="flex items-start gap-2 text-sm text-slate-700">
                        <CheckCircle2 className="w-4 h-4 text-cyan-600 shrink-0 mt-0.5" /> {s}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-xl px-4 py-3 text-xs leading-relaxed border border-slate-200 bg-slate-50 text-slate-600">
                  <strong className="text-slate-800">Disclaimer:</strong> AI-assisted result — not a veterinary diagnosis.
                  Consult a qualified professional for treatment.
                </div>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
