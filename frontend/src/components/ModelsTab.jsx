import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { Award, Info } from 'lucide-react';

export default function ModelsTab({ metricsData }) {
  if (!metricsData) return null;

  const { metrics } = metricsData;
  const chartData = metrics.models.map((m) => ({
    name: m.model_name,
    'PR-AUC': m.validation_metrics.pr_auc,
    'ROC-AUC': m.validation_metrics.roc_auc,
    'F1-Score': m.validation_metrics.f1_score,
  }));

  const testCm = metrics.final_test_evaluation_default_threshold.confusion_matrix;
  const topFeatures = metrics.feature_importance.slice(0, 12);

  return (
    <div className="space-y-6">
      {/* Why not accuracy */}
      <div className="flex items-start gap-3 rounded-xl border border-blue-500/30 bg-blue-950/20 p-4">
        <Info className="mt-0.5 h-5 w-5 shrink-0 text-blue-400" />
        <div>
          <h3 className="text-sm font-semibold text-blue-200">
            Why Accuracy Alone Is Insufficient ({metrics.selection_criterion})
          </h3>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">{metrics.why_not_accuracy}</p>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
        <h2 className="text-lg font-semibold text-white">Model Comparison (Validation Set)</h2>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 text-xs uppercase text-slate-400">
              <tr>
                <th className="py-3 pr-4">Model</th>
                <th className="py-3 pr-4">Best Params</th>
                <th className="py-3 pr-4">PR-AUC</th>
                <th className="py-3 pr-4">ROC-AUC</th>
                <th className="py-3 pr-4">Precision</th>
                <th className="py-3 pr-4">Recall</th>
                <th className="py-3 pr-4">F1-Score</th>
                <th className="py-3">Train Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {metrics.models.map((m) => {
                const isBest = m.model_name === metrics.best_model;
                const vm = m.validation_metrics;
                return (
                  <tr key={m.model_name} className={isBest ? 'bg-blue-500/10' : ''}>
                    <td className="py-3 pr-4 font-semibold text-white">
                      <div className="flex items-center gap-2">
                        {m.model_name}
                        {isBest && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-blue-500/20 px-2 py-0.5 text-[11px] font-medium text-blue-300">
                            <Award className="h-3 w-3" /> Selected
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-3 pr-4 font-mono text-xs text-slate-300">{m.best_params}</td>
                    <td className="py-3 pr-4 font-semibold text-sky-400">{vm.pr_auc.toFixed(4)}</td>
                    <td className="py-3 pr-4 text-slate-200">{vm.roc_auc.toFixed(4)}</td>
                    <td className="py-3 pr-4 text-slate-200">{vm.precision.toFixed(4)}</td>
                    <td className="py-3 pr-4 text-slate-200">{vm.recall.toFixed(4)}</td>
                    <td className="py-3 pr-4 text-slate-200">{vm.f1_score.toFixed(4)}</td>
                    <td className="py-3 text-slate-400">{m.training_seconds}s</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Charts: Model Metrics + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
          <h3 className="text-base font-semibold text-white">Validation Performance Comparison</h3>
          <div className="mt-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                  }}
                />
                <Legend />
                <Bar dataKey="PR-AUC" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="ROC-AUC" fill="#6366f1" radius={[4, 4, 0, 0]} />
                <Bar dataKey="F1-Score" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
          <h3 className="text-base font-semibold text-white">
            Untouched Test Set Confusion Matrix ({metrics.best_model} @ 0.50)
          </h3>
          <p className="mt-1 text-xs text-slate-400">
            PR-AUC: {metrics.final_test_evaluation_default_threshold.pr_auc} · ROC-AUC:{' '}
            {metrics.final_test_evaluation_default_threshold.roc_auc}
          </p>
          <div className="mt-6 grid grid-cols-2 gap-4">
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-5 text-center">
              <div className="text-xs font-medium uppercase text-emerald-300">True Negative (TN)</div>
              <div className="mt-2 text-3xl font-bold text-white">{testCm.tn.toLocaleString()}</div>
              <div className="mt-1 text-xs text-slate-400">Legit correctly cleared</div>
            </div>
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-5 text-center">
              <div className="text-xs font-medium uppercase text-amber-300">False Positive (FP)</div>
              <div className="mt-2 text-3xl font-bold text-white">{testCm.fp.toLocaleString()}</div>
              <div className="mt-1 text-xs text-slate-400">Legit falsely flagged</div>
            </div>
            <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 p-5 text-center">
              <div className="text-xs font-medium uppercase text-rose-300">False Negative (FN)</div>
              <div className="mt-2 text-3xl font-bold text-white">{testCm.fn.toLocaleString()}</div>
              <div className="mt-1 text-xs text-slate-400">Fraud missed</div>
            </div>
            <div className="rounded-xl border border-blue-500/30 bg-blue-950/20 p-5 text-center">
              <div className="text-xs font-medium uppercase text-blue-300">True Positive (TP)</div>
              <div className="mt-2 text-3xl font-bold text-white">{testCm.tp.toLocaleString()}</div>
              <div className="mt-1 text-xs text-slate-400">Fraud caught</div>
            </div>
          </div>
        </div>
      </div>

      {/* Global Feature Importance */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
        <h3 className="text-base font-semibold text-white">
          Top 12 Global Feature Importances ({metrics.best_model})
        </h3>
        <div className="mt-4 h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={topFeatures} layout="vertical" margin={{ left: 10, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis type="number" stroke="#94a3b8" fontSize={12} />
              <YAxis dataKey="feature" type="category" stroke="#cbd5e1" fontSize={12} width={60} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  color: '#f8fafc',
                }}
              />
              <Bar dataKey="importance" name="Normalized Importance" fill="#38bdf8" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
