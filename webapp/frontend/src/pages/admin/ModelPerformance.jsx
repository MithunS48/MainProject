import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  Fish, Cpu, Layers, Sparkles, BrainCircuit, ClipboardCheck, ArrowRight,
  Target, TrendingUp, Activity, Award, FlaskConical, CheckCircle2, AlertTriangle,
} from "lucide-react";
import { getModelInfo, getCalibrationResults } from "../../api/endpoints";

const STAGE_ICONS = {
  "Input Fish Image": Fish,
  MobileNetV2: Cpu,
  ConvNeXt: Layers,
  "Feature Fusion": Sparkles,
  "Polynomial SVM": BrainCircuit,
  "Disease Prediction": ClipboardCheck,
};

const TABS = ["Architecture", "Calibration"];

export default function ModelPerformance() {
  const [info, setInfo]           = useState(null);
  const [calib, setCalib]         = useState(null);
  const [calibError, setCalibError] = useState("");
  const [loading, setLoading]     = useState(true);
  const [tab, setTab]             = useState("Architecture");

  useEffect(() => {
    (async () => {
      try {
        const res = await getModelInfo();
        setInfo(res.data);
      } catch {
        setInfo(null);
      } finally {
        setLoading(false);
      }
    })();
  }, []);

  useEffect(() => {
    if (tab !== "Calibration" || calib || calibError) return;
    (async () => {
      try {
        const res = await getCalibrationResults();
        setCalib(res.data);
      } catch (err) {
        setCalibError(
          err.response?.data?.detail ||
          "Calibration results not found. Run: python src/calibrate_svm.py"
        );
      }
    })();
  }, [tab, calib, calibError]);

  return (
    <div className="space-y-8">
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }}>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">Model Information</h1>
        <p className="text-slate-500 mt-1">
          Architecture, performance metrics, and Platt calibration results for the deployed classifier.
        </p>
      </motion.div>

      {/* Tab switcher */}
      <div className="flex gap-2 border-b border-slate-200">
        {TABS.map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={`px-5 py-2.5 text-sm font-semibold transition-colors border-b-2 -mb-px ${
              tab === t
                ? "border-ocean-500 text-ocean-600"
                : "border-transparent text-slate-500 hover:text-slate-700"
            }`}
          >
            {t}
          </button>
        ))}
      </div>

      {loading ? (
        <div className="text-slate-400 text-sm py-16 text-center">Loading…</div>
      ) : tab === "Architecture" ? (
        <>
          {/* Pipeline diagram */}
          <div className="glass-card rounded-3xl p-6 sm:p-8">
            <h2 className="font-display font-semibold text-slate-900 mb-6">Pipeline Architecture</h2>
            <div className="flex flex-wrap items-center justify-center gap-3">
              {(info?.pipeline || []).map((step, i) => {
                const Icon = STAGE_ICONS[step.step] || Sparkles;
                return (
                  <div key={step.step} className="flex items-center gap-3">
                    <motion.div
                      initial={{ opacity: 0, scale: 0.85 }}
                      animate={{ opacity: 1, scale: 1 }}
                      transition={{ delay: i * 0.08 }}
                      whileHover={{ y: -4 }}
                      className="glass-card rounded-2xl px-5 py-5 flex flex-col items-center gap-2 min-w-[150px] text-center hover:shadow-glow-ocean transition-shadow"
                    >
                      <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-ocean-500 to-seaweed-500 flex items-center justify-center">
                        <Icon className="w-5 h-5 text-white" />
                      </div>
                      <div className="text-sm font-semibold text-slate-900">{step.step}</div>
                      <div className="text-xs text-slate-500">{step.detail}</div>
                    </motion.div>
                    {i < (info?.pipeline?.length || 0) - 1 && (
                      <ArrowRight className="w-5 h-5 text-slate-300 hidden sm:block" />
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Headline metrics */}
          <div className="grid sm:grid-cols-3 gap-4">
            <MetricCard icon={Target}    label="Test Accuracy" value={`${(info?.accuracy * 100).toFixed(2)}%`} accent="seaweed" />
            <MetricCard icon={TrendingUp} label="F1-Score"     value={info?.f1_score?.toFixed(4)}             accent="ocean"   />
            <MetricCard icon={Activity}  label="Macro AUC"     value={info?.auc?.toFixed(4)}                  accent="coral"   />
          </div>

          {/* Test set results */}
          <div className="glass-card rounded-2xl p-6 sm:p-8">
            <h2 className="font-display font-semibold text-slate-900 mb-4 flex items-center gap-2">
              <Award className="w-4 h-4 text-ocean-500" /> Test Set Results
            </h2>
            <div className="grid sm:grid-cols-3 gap-4">
              <div className="bg-slate-50 rounded-xl p-4 text-center">
                <div className="text-2xl font-display font-bold text-slate-900">{info?.test_samples}</div>
                <div className="text-xs text-slate-500 mt-1">Total Test Samples</div>
              </div>
              <div className="bg-seaweed-50 rounded-xl p-4 text-center">
                <div className="text-2xl font-display font-bold text-seaweed-600">{info?.correct_predictions}</div>
                <div className="text-xs text-slate-500 mt-1">Correct Predictions</div>
              </div>
              <div className="bg-coral-50 rounded-xl p-4 text-center">
                <div className="text-2xl font-display font-bold text-coral-600">{info?.incorrect_predictions}</div>
                <div className="text-xs text-slate-500 mt-1">Incorrect Predictions</div>
              </div>
            </div>
          </div>

          {/* Feature dims + classifier */}
          <div className="grid sm:grid-cols-2 gap-6">
            <div className="glass-card rounded-2xl p-6">
              <h3 className="font-display font-semibold text-slate-900 mb-4">Feature Dimensions</h3>
              <div className="space-y-3">
                {Object.entries(info?.feature_dimensions || {}).map(([k, v]) => (
                  <div key={k} className="flex justify-between text-sm">
                    <span className="text-slate-500">{k}</span>
                    <span className="text-slate-900 font-semibold">{v}-d</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="glass-card rounded-2xl p-6">
              <h3 className="font-display font-semibold text-slate-900 mb-4">Classifier Configuration</h3>
              <p className="text-sm text-slate-600 leading-relaxed">{info?.classifier}</p>
            </div>
          </div>

          {/* Rationale */}
          <div className="glass-card rounded-2xl p-6 sm:p-8">
            <h2 className="font-display font-semibold text-slate-900 mb-3">Why Feature Fusion?</h2>
            <p className="text-sm text-slate-500 leading-relaxed">
              MobileNetV2 and ConvNeXt learn complementary visual representations — MobileNetV2's
              efficient depthwise-separable convolutions capture fine-grained local texture patterns
              (useful for detecting lesions and discoloration), while ConvNeXt's modern architecture
              captures broader structural and contextual patterns. Concatenating their 1,280-d and
              768-d feature vectors into a single 2,048-d representation gives the downstream
              classifier access to both perspectives simultaneously. Empirically, this fused
              representation outperformed either individual CNN, and tuning to a Polynomial-kernel
              SVM pushed the final accuracy to 98.29% — the best result across every architecture
              and fusion combination tested during this research.
            </p>
          </div>
        </>
      ) : (
        /* ── Calibration tab ── */
        <CalibrationPanel calib={calib} calibError={calibError} />
      )}
    </div>
  );
}

// ─── Calibration Panel ───────────────────────────────────────────────────────
function CalibrationPanel({ calib, calibError }) {
  if (calibError) {
    return (
      <div className="glass-card rounded-2xl p-8 text-center space-y-3">
        <AlertTriangle className="w-10 h-10 text-amber-400 mx-auto" />
        <p className="text-slate-700 font-semibold">Calibration results not generated yet</p>
        <p className="text-sm text-slate-500 max-w-lg mx-auto">{calibError}</p>
        <div className="mt-4 bg-slate-50 rounded-xl p-4 text-left font-mono text-xs text-slate-700 max-w-md mx-auto">
          cd e:\main\MainProject<br />
          python src/calibrate_svm.py
        </div>
        <p className="text-xs text-slate-400">
          This runs once (~2 min) and saves results permanently. Reload this page afterwards.
        </p>
      </div>
    );
  }

  if (!calib) {
    return <div className="text-slate-400 text-sm py-16 text-center">Loading calibration results…</div>;
  }

  const before = calib.before_calibration;
  const after  = calib.after_calibration;
  const imp    = calib.improvement;

  return (
    <div className="space-y-6">

      {/* What is calibration */}
      <div className="glass-card rounded-2xl p-6 border-l-4 border-ocean-400">
        <h3 className="font-display font-semibold text-slate-900 mb-2 flex items-center gap-2">
          <FlaskConical className="w-4 h-4 text-ocean-500" /> What is Platt Calibration?
        </h3>
        <p className="text-sm text-slate-600 leading-relaxed">
          An SVM's decision function scores measure distance from the decision boundary — not
          true probabilities. Raw softmax over these scores is systematically miscalibrated:
          the model appears overconfident (a 95% score does not mean 95% accuracy).
          Platt Scaling fits a logistic regression on the validation set's SVM scores to map
          them to properly calibrated probabilities. The result is measured with
          <strong className="text-slate-800"> Expected Calibration Error (ECE)</strong> — lower is better.
        </p>
        <div className="mt-3 flex items-center gap-2 text-xs text-slate-500">
          <span className="px-2 py-0.5 rounded-full bg-slate-100">Method: {calib.calibration_method}</span>
          <span className="px-2 py-0.5 rounded-full bg-slate-100">Fitted on: {calib.fitted_on} (n={calib.n_val})</span>
          <span className="px-2 py-0.5 rounded-full bg-slate-100">Evaluated on: {calib.evaluated_on} (n={calib.n_test})</span>
        </div>
      </div>

      {/* Summary comparison cards */}
      <div className="grid sm:grid-cols-3 gap-4">
        <ImprovementCard
          label="ECE Reduction"
          before={before.macro_ece}
          after={after.macro_ece}
          delta={imp.ece_reduction}
          description="Expected Calibration Error — measures average gap between confidence and actual accuracy"
        />
        <ImprovementCard
          label="MCE Reduction"
          before={before.macro_mce}
          after={after.macro_mce}
          delta={imp.mce_reduction}
          description="Maximum Calibration Error — worst-case gap across confidence bins"
        />
        <ImprovementCard
          label="Brier Score Reduction"
          before={before.macro_brier}
          after={after.macro_brier}
          delta={imp.brier_reduction}
          description="Brier Score — mean squared error between probability and actual outcome (lower = better)"
        />
      </div>

      {/* Per-class breakdown */}
      <div className="glass-card rounded-2xl p-6">
        <h3 className="font-display font-semibold text-slate-900 mb-4">Per-Class ECE — Before vs. After</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200">
                <th className="text-left py-2 px-3 text-xs font-semibold text-slate-400 uppercase tracking-wide">Class</th>
                <th className="text-right py-2 px-3 text-xs font-semibold text-slate-400 uppercase tracking-wide">ECE Before</th>
                <th className="text-right py-2 px-3 text-xs font-semibold text-slate-400 uppercase tracking-wide">ECE After</th>
                <th className="text-right py-2 px-3 text-xs font-semibold text-slate-400 uppercase tracking-wide">Improvement</th>
                <th className="text-right py-2 px-3 text-xs font-semibold text-slate-400 uppercase tracking-wide">Brier After</th>
              </tr>
            </thead>
            <tbody>
              {["EUS", "gill", "healthy", "red_spot"].map((cls) => {
                const eceBefore = before.per_class_ece[cls];
                const eceAfter  = after.per_class_ece[cls];
                const reduction = (eceBefore - eceAfter).toFixed(4);
                const improved  = eceAfter < eceBefore;
                return (
                  <tr key={cls} className="border-b border-slate-100 hover:bg-slate-50 transition-colors">
                    <td className="py-3 px-3 font-medium text-slate-800">{cls}</td>
                    <td className="py-3 px-3 text-right text-slate-600">{eceBefore.toFixed(4)}</td>
                    <td className="py-3 px-3 text-right font-semibold text-slate-900">{eceAfter.toFixed(4)}</td>
                    <td className="py-3 px-3 text-right">
                      <span className={`inline-flex items-center gap-1 text-xs font-semibold ${improved ? "text-seaweed-600" : "text-coral-600"}`}>
                        {improved ? <CheckCircle2 className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
                        {improved ? `↓ ${reduction}` : `↑ ${Math.abs(reduction)}`}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right text-slate-600">{after.per_class_brier[cls].toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
            <tfoot>
              <tr className="bg-slate-50">
                <td className="py-3 px-3 font-semibold text-slate-700">Macro Average</td>
                <td className="py-3 px-3 text-right font-semibold text-slate-700">{before.macro_ece.toFixed(4)}</td>
                <td className="py-3 px-3 text-right font-bold text-slate-900">{after.macro_ece.toFixed(4)}</td>
                <td className="py-3 px-3 text-right">
                  <span className="inline-flex items-center gap-1 text-xs font-bold text-seaweed-600">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    ↓ {imp.ece_reduction.toFixed(4)}
                  </span>
                </td>
                <td className="py-3 px-3 text-right font-semibold text-slate-700">{after.macro_brier.toFixed(4)}</td>
              </tr>
            </tfoot>
          </table>
        </div>
      </div>

      {/* Reliability diagram images */}
      <div className="grid sm:grid-cols-2 gap-6">
        <ReliabilityImage
          label="Before Calibration"
          src="/static/research/calibration/reliability_before.png"
          subtitle="Softmax over SVM decision scores"
        />
        <ReliabilityImage
          label="After Calibration"
          src="/static/research/calibration/reliability_after.png"
          subtitle="Platt Scaling (LogisticRegression, one-vs-rest)"
        />
      </div>

      <div className="bg-sky-50 border border-sky-200 rounded-xl px-5 py-4 text-sm text-sky-700 leading-relaxed">
        <strong className="text-sky-900">Research note:</strong> A perfectly calibrated model's reliability
        diagram bars align exactly with the diagonal. Bars above the diagonal indicate underconfidence;
        bars below indicate overconfidence. Platt Scaling brings the model closer to the diagonal,
        meaning the percentage confidence shown to the farmer is a more truthful estimate of the
        model's actual accuracy at that confidence level.
      </div>
    </div>
  );
}

function ImprovementCard({ label, before, after, delta, description }) {
  return (
    <div className="glass-card rounded-2xl p-5 space-y-3">
      <div className="text-xs font-semibold text-slate-500 uppercase tracking-wide">{label}</div>
      <div className="flex items-end gap-3">
        <div className="text-center">
          <div className="text-lg font-display font-bold text-slate-400 line-through">{before.toFixed(4)}</div>
          <div className="text-xs text-slate-400 mt-0.5">before</div>
        </div>
        <ArrowRight className="w-4 h-4 text-slate-300 mb-4" />
        <div className="text-center">
          <div className="text-2xl font-display font-bold text-seaweed-600">{after.toFixed(4)}</div>
          <div className="text-xs text-slate-500 mt-0.5">after</div>
        </div>
      </div>
      <div className="text-xs font-bold text-seaweed-600 flex items-center gap-1">
        <CheckCircle2 className="w-3.5 h-3.5" /> ↓ {delta.toFixed(4)} reduction
      </div>
      <p className="text-xs text-slate-400 leading-relaxed">{description}</p>
    </div>
  );
}

function ReliabilityImage({ label, src, subtitle }) {
  return (
    <div className="glass-card rounded-2xl p-5">
      <div className="font-semibold text-slate-800 text-sm mb-0.5">{label}</div>
      <div className="text-xs text-slate-400 mb-3">{subtitle}</div>
      <img
        src={src}
        alt={label}
        className="w-full rounded-xl border border-slate-100"
        onError={(e) => {
          e.target.style.display = "none";
          e.target.nextSibling.style.display = "flex";
        }}
      />
      <div
        className="hidden w-full h-32 rounded-xl bg-slate-50 border border-slate-200 items-center justify-center text-xs text-slate-400"
      >
        Image not yet generated — run calibrate_svm.py
      </div>
    </div>
  );
}

function MetricCard({ icon: Icon, label, value, accent }) {
  const accentMap = {
    ocean:   "from-ocean-400 to-ocean-600",
    seaweed: "from-seaweed-400 to-seaweed-600",
    coral:   "from-coral-400 to-coral-600",
  };
  return (
    <div className="glass-card rounded-2xl p-6 flex items-center gap-4">
      <div className={`w-11 h-11 rounded-xl bg-gradient-to-br ${accentMap[accent]} flex items-center justify-center shrink-0`}>
        <Icon className="w-5 h-5 text-white" />
      </div>
      <div>
        <div className="text-2xl font-display font-bold text-slate-900">{value}</div>
        <div className="text-xs text-slate-500">{label}</div>
      </div>
    </div>
  );
}
