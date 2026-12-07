import { useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from 'recharts';
import { Upload, Play, ShieldCheck, AlertTriangle, ShieldAlert, History } from 'lucide-react';
import { api } from '../api';

const DECISION_STYLES = {
  APPROVE: {
    badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
    bar: '#10b981',
    icon: ShieldCheck,
  },
  REVIEW: {
    badge: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
    bar: '#f59e0b',
    icon: AlertTriangle,
  },
  BLOCK: {
    badge: 'bg-rose-500/15 text-rose-300 border-rose-500/40',
    bar: '#f43f5e',
    icon: ShieldAlert,
  },
};

export default function PredictTab({ samples }) {
  const [selectedId, setSelectedId] = useState(samples?.[0]?.id || '');
  const [singleResult, setSingleResult] = useState(null);
  const [singleLoading, setSingleLoading] = useState(false);
  const [singleError, setSingleError] = useState('');

  const [batchFile, setBatchFile] = useState(null);
  const [batchResult, setBatchResult] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState('');

  const [history, setHistory] = useState([]);

  const selectedSample = samples.find((s) => s.id === selectedId) || samples[0];

  const handleSinglePredict = async () => {
    if (!selectedSample) return;
    setSingleLoading(true);
    setSingleError('');
    try {
      const res = await api.predictSingle(selectedSample.id, selectedSample.features);
      setSingleResult({ ...res, amount: selectedSample.amount });
      setHistory((prev) => [
        {
          id: selectedSample.id,
          amount: selectedSample.amount,
          decision: res.decision,
          risk_percentage: res.risk_percentage,
          timestamp: new Date().toLocaleTimeString(),
        },
        ...prev.slice(0, 14),
      ]);
    } catch (err) {
      setSingleError(err.message);
    } finally {
      setSingleLoading(false);
    }
  };

  const handleBatchUpload = async (e) => {
    e.preventDefault();
    if (!batchFile) return;
    setBatchLoading(true);
    setBatchError('');
    try {
      const res = await api.predictBatch(batchFile);
      setBatchResult(res);
    } catch (err) {
      setBatchError(err.message);
    } finally {
      setBatchLoading(false);
    }
  };

  const style = singleResult ? DECISION_STYLES[singleResult.decision] : null;
  const DecisionIcon = style?.icon;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Single Held-Out Transaction Selector */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
          <h2 className="text-lg font-semibold text-white">Single Transaction Analysis</h2>
          <p className="mt-1 text-xs text-slate-400">
            Select a real held-out test transaction (features Time, V1–V28, Amount; target Class excluded).
          </p>

          <div className="mt-4 space-y-4">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Held-Out Test Transaction
              </label>
              <select
                value={selectedSample?.id || ''}
                onChange={(e) => setSelectedId(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-[#071024] px-3 py-2.5 text-sm text-slate-100 focus:border-blue-500 focus:outline-none"
              >
                {samples.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.id} — ${s.amount.toFixed(2)} (Hour {s.time_hours}h)
                  </option>
                ))}
              </select>
            </div>

            {selectedSample && (
              <div className="grid grid-cols-3 gap-3 rounded-lg border border-slate-800 bg-[#071024] p-3 text-xs">
                <div>
                  <span className="text-slate-400">Amount</span>
                  <div className="mt-0.5 font-semibold text-white">${selectedSample.amount.toFixed(2)}</div>
                </div>
                <div>
                  <span className="text-slate-400">Elapsed Time</span>
                  <div className="mt-0.5 font-semibold text-white">{selectedSample.time_hours} hrs</div>
                </div>
                <div>
                  <span className="text-slate-400">Key PCA (V14 / V17)</span>
                  <div className="mt-0.5 font-semibold text-slate-200">
                    {selectedSample.features.V14.toFixed(2)} / {selectedSample.features.V17.toFixed(2)}
                  </div>
                </div>
              </div>
            )}

            <button
              onClick={handleSinglePredict}
              disabled={singleLoading || !selectedSample}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-500 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {singleLoading ? 'Scoring Transaction...' : 'Run Fraud Risk Prediction'}
            </button>

            {singleError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">
                {singleError}
              </div>
            )}
          </div>

          {singleResult && style && DecisionIcon && (
            <div className="mt-6 space-y-4 border-t border-slate-800 pt-5">
              <div className="flex items-center justify-between">
                <div>
                  <span className="text-xs uppercase tracking-wider text-slate-400">Decision</span>
                  <div className="mt-1 flex items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-bold ${style.badge}`}
                    >
                      <DecisionIcon className="h-4 w-4" />
                      {singleResult.decision}
                    </span>
                    <span className="text-xs text-slate-400">
                      Risk Level: <strong className="text-slate-200">{singleResult.risk_level}</strong>
                    </span>
                  </div>
                </div>
                <div className="text-right">
                  <span className="text-xs uppercase tracking-wider text-slate-400">
                    Fraud Probability
                  </span>
                  <div className="mt-0.5 text-2xl font-bold text-white">
                    {singleResult.risk_percentage}%
                  </div>
                </div>
              </div>

              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full transition-all duration-500"
                  style={{
                    width: `${Math.min(100, Math.max(2, singleResult.risk_percentage))}%`,
                    backgroundColor: style.bar,
                  }}
                />
              </div>

              <p className="rounded-lg border border-slate-800 bg-[#071024] p-3 text-xs leading-relaxed text-slate-300">
                {singleResult.reason}
              </p>

              <div>
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Top Feature Contributions (TreeSHAP)
                </h4>
                <div className="h-48">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={singleResult.top_contributors}
                      layout="vertical"
                      margin={{ left: 10, right: 16 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                      <YAxis dataKey="feature" type="category" stroke="#cbd5e1" fontSize={11} width={55} />
                      <ReferenceLine x={0} stroke="#475569" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '8px',
                          color: '#f8fafc',
                        }}
                      />
                      <Bar dataKey="contribution" name="Log-Odds Impact" radius={[0, 4, 4, 0]}>
                        {singleResult.top_contributors.map((entry, index) => (
                          <Cell
                            key={`cell-${index}`}
                            fill={entry.contribution >= 0 ? '#f43f5e' : '#10b981'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Batch CSV Prediction */}
        <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
          <h2 className="text-lg font-semibold text-white">Batch CSV Scoring</h2>
          <p className="mt-1 text-xs text-slate-400">
            Upload a CSV containing <code className="text-blue-300">Time, V1–V28, Amount</code> (any{' '}
            <code className="text-blue-300">Class</code> column is automatically stripped).
          </p>

          <form onSubmit={handleBatchUpload} className="mt-4 space-y-4">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-[#071024] p-6 text-center transition hover:border-blue-500">
              <Upload className="h-8 w-8 text-blue-400" />
              <span className="mt-2 text-sm font-medium text-slate-200">
                {batchFile ? batchFile.name : 'Choose CSV file to score'}
              </span>
              <span className="mt-1 text-xs text-slate-400">Max 15 MB · UTF-8 CSV</span>
              <input
                type="file"
                accept=".csv"
                className="hidden"
                onChange={(e) => setBatchFile(e.target.files?.[0] || null)}
              />
            </label>

            <button
              type="submit"
              disabled={!batchFile || batchLoading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:opacity-50"
            >
              {batchLoading ? 'Scoring Batch...' : 'Score Uploaded CSV'}
            </button>

            {batchError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-300">
                {batchError}
              </div>
            )}
          </form>

          {batchResult && (
            <div className="mt-6 space-y-4 border-t border-slate-800 pt-5">
              <div className="grid grid-cols-3 gap-3 text-center">
                <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3">
                  <div className="text-xs text-emerald-300">APPROVE</div>
                  <div className="mt-1 text-xl font-bold text-white">
                    {batchResult.summary.APPROVE}
                  </div>
                </div>
                <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-3">
                  <div className="text-xs text-amber-300">REVIEW</div>
                  <div className="mt-1 text-xl font-bold text-white">
                    {batchResult.summary.REVIEW}
                  </div>
                </div>
                <div className="rounded-lg border border-rose-500/30 bg-rose-950/20 p-3">
                  <div className="text-xs text-rose-300">BLOCK</div>
                  <div className="mt-1 text-xl font-bold text-white">
                    {batchResult.summary.BLOCK}
                  </div>
                </div>
              </div>

              <div className="max-h-64 overflow-y-auto rounded-lg border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-[#071024] text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Row</th>
                      <th className="px-3 py-2">Amount</th>
                      <th className="px-3 py-2">Risk %</th>
                      <th className="px-3 py-2">Decision</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {batchResult.predictions.map((row) => (
                      <tr key={row.row_index} className="hover:bg-slate-800/30">
                        <td className="px-3 py-2 text-slate-300">#{row.row_index + 1}</td>
                        <td className="px-3 py-2 text-slate-200">${row.amount.toFixed(2)}</td>
                        <td className="px-3 py-2 text-slate-200">{row.risk_percentage}%</td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                              DECISION_STYLES[row.decision].badge
                            }`}
                          >
                            {row.decision}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Transaction History */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
        <div className="flex items-center gap-2">
          <History className="h-5 w-5 text-blue-400" />
          <h3 className="text-base font-semibold text-white">Recent Prediction History</h3>
        </div>
        {history.length === 0 ? (
          <p className="mt-3 text-xs text-slate-400">
            Run a single transaction prediction above to record it in your session audit log.
          </p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Time</th>
                  <th className="py-2 pr-4">Transaction ID</th>
                  <th className="py-2 pr-4">Amount</th>
                  <th className="py-2 pr-4">Fraud Probability</th>
                  <th className="py-2">Decision</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {history.map((item, idx) => (
                  <tr key={idx}>
                    <td className="py-2 pr-4 text-slate-400">{item.timestamp}</td>
                    <td className="py-2 pr-4 font-mono text-slate-200">{item.id}</td>
                    <td className="py-2 pr-4 text-slate-200">${item.amount.toFixed(2)}</td>
                    <td className="py-2 pr-4 text-slate-200">{item.risk_percentage}%</td>
                    <td className="py-2">
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                          DECISION_STYLES[item.decision].badge
                        }`}
                      >
                        {item.decision}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
