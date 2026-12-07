import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
} from 'recharts';
import { ShieldCheck, AlertTriangle, ShieldAlert, Database, Activity } from 'lucide-react';

export default function OverviewTab({ eda, metricsData, modelInfo }) {
  if (!eda || !metricsData || !modelInfo) return null;

  const { dataset, class_distribution, hourly_pattern, amount_buckets, key_patterns } = eda;
  const { policy, metrics } = metricsData;
  const testPolicy = policy.test_policy_evaluation;
  const bestModelEntry = metrics.models.find((m) => m.model_name === metrics.best_model);

  const cards = [
    {
      label: 'Total Transactions',
      value: dataset.rows.toLocaleString(),
      sub: `${dataset.missing_values} missing · ${dataset.duplicate_rows.toLocaleString()} duplicates removed pre-split`,
      icon: Database,
      accent: 'text-sky-400',
    },
    {
      label: 'Fraud Prevalence',
      value: `${class_distribution.fraud_percentage}%`,
      sub: `${class_distribution.fraudulent.toLocaleString()} fraud vs ${class_distribution.legitimate.toLocaleString()} legit (${class_distribution.imbalance_ratio}:1)`,
      icon: AlertTriangle,
      accent: 'text-amber-400',
    },
    {
      label: 'Champion Model',
      value: metrics.best_model,
      sub: `Val PR-AUC: ${bestModelEntry?.validation_metrics.pr_auc} · ROC-AUC: ${bestModelEntry?.validation_metrics.roc_auc}`,
      icon: Activity,
      accent: 'text-emerald-400',
    },
    {
      label: 'Test Fraud Capture',
      value: `${(testPolicy.fraud_capture_rate_review_plus_block * 100).toFixed(1)}%`,
      sub: `Thresholds: Review >= ${(policy.thresholds.t_review * 100).toFixed(1)}% · Block >= ${(policy.thresholds.t_block * 100).toFixed(1)}%`,
      icon: ShieldCheck,
      accent: 'text-blue-400',
    },
  ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {cards.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.label}
              className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-5 shadow-lg"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  {card.label}
                </span>
                <Icon className={`h-5 w-5 ${card.accent}`} />
              </div>
              <div className="mt-2 text-2xl font-bold text-white">{card.value}</div>
              <p className="mt-1 text-xs text-slate-400">{card.sub}</p>
            </div>
          );
        })}
      </div>

      {/* Three-Tier Decision Policy Summary on Untouched Test Set */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
        <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Three-Tier Fraud Decision Policy (Untouched Test Set, N = {testPolicy.total_transactions.toLocaleString()})
            </h2>
            <p className="text-sm text-slate-400">
              Thresholds optimized strictly on validation data to balance fraud capture against false-positive friction.
            </p>
          </div>
          <span className="inline-flex items-center rounded-full border border-blue-500/30 bg-blue-500/10 px-3 py-1 text-xs font-medium text-blue-300">
            BLOCK Precision: {(testPolicy.block_precision * 100).toFixed(2)}%
          </span>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded-lg border border-emerald-500/25 bg-emerald-950/20 p-4">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-emerald-400">APPROVE</span>
              <ShieldCheck className="h-5 w-5 text-emerald-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-white">
              {testPolicy.approve.count.toLocaleString()}
            </div>
            <p className="mt-1 text-xs text-slate-300">
              {testPolicy.approve.pct_of_total}% of traffic · {policy.rules.APPROVE}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Legitimate: {testPolicy.approve.legit_count.toLocaleString()} · Missed Fraud: {testPolicy.approve.fraud_count}
            </p>
          </div>

          <div className="rounded-lg border border-amber-500/25 bg-amber-950/20 p-4">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-amber-400">REVIEW</span>
              <AlertTriangle className="h-5 w-5 text-amber-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-white">
              {testPolicy.review.count.toLocaleString()}
            </div>
            <p className="mt-1 text-xs text-slate-300">
              {testPolicy.review.pct_of_total}% of traffic · {policy.rules.REVIEW}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Legitimate: {testPolicy.review.legit_count.toLocaleString()} · Fraud Flagged: {testPolicy.review.fraud_count}
            </p>
          </div>

          <div className="rounded-lg border border-rose-500/25 bg-rose-950/20 p-4">
            <div className="flex items-center justify-between">
              <span className="text-sm font-semibold text-rose-400">BLOCK</span>
              <ShieldAlert className="h-5 w-5 text-rose-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-white">
              {testPolicy.block.count.toLocaleString()}
            </div>
            <p className="mt-1 text-xs text-slate-300">
              {testPolicy.block.pct_of_total}% of traffic · {policy.rules.BLOCK}
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Legitimate: {testPolicy.block.legit_count.toLocaleString()} · Fraud Blocked: {testPolicy.block.fraud_count}
            </p>
          </div>
        </div>
      </div>

      {/* EDA Analytics Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
          <h3 className="text-base font-semibold text-white">Hourly Fraud Rate (%)</h3>
          <p className="mb-4 text-xs text-slate-400">
            Fraud percentage across 24-hour transaction cycle (Time modulo 24h)
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={hourly_pattern}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="hour" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="fraud_rate_pct"
                  name="Fraud Rate (%)"
                  stroke="#38bdf8"
                  strokeWidth={2.5}
                  dot={{ r: 3, fill: '#38bdf8' }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
          <h3 className="text-base font-semibold text-white">Fraud Rate by Transaction Amount</h3>
          <p className="mb-4 text-xs text-slate-400">
            Percentage of fraudulent transactions across USD amount buckets
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={amount_buckets}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bucket" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    color: '#f8fafc',
                  }}
                />
                <Bar dataKey="fraud_rate_pct" name="Fraud Rate (%)" fill="#3b82f6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Key Findings */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0c162d] p-6">
        <h3 className="text-base font-semibold text-white">Key EDA & Policy Insights</h3>
        <ul className="mt-3 space-y-2 text-sm text-slate-300">
          {key_patterns.map((item, idx) => (
            <li key={idx} className="flex items-start gap-2">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-blue-400" />
              <span>{item}</span>
            </li>
          ))}
          <li className="flex items-start gap-2">
            <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-400" />
            <span>{policy.optimization_rationale.tradeoffs}</span>
          </li>
        </ul>
      </div>
    </div>
  );
}
