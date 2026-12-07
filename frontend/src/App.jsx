import { useEffect, useState } from 'react';
import { Shield, BarChart3, Cpu, Activity, RefreshCw } from 'lucide-react';
import { api } from './api';
import OverviewTab from './components/OverviewTab';
import PredictTab from './components/PredictTab';
import ModelsTab from './components/ModelsTab';

const TABS = [
  { id: 'overview', label: 'Overview & Analytics', icon: BarChart3 },
  { id: 'predict', label: 'Fraud Scoring & Batch', icon: Activity },
  { id: 'models', label: 'Model Comparison & XAI', icon: Cpu },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [health, setHealth] = useState(null);
  const [eda, setEda] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadDashboard = async () => {
    setLoading(true);
    setError('');
    try {
      const [h, e, m, info, s] = await Promise.all([
        api.getHealth(),
        api.getEda(),
        api.getMetrics(),
        api.getModelInfo(),
        api.getSampleTransactions(),
      ]);
      setHealth(h);
      setEda(e);
      setMetricsData(m);
      setModelInfo(info);
      setSamples(s);
    } catch (err) {
      setError(
        `Could not connect to FastAPI backend at ${api.baseUrl}. Ensure uvicorn is running (${err.message}).`
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  return (
    <div className="min-h-screen bg-[#060d1f] text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-[#071024]/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-600/20 ring-1 ring-blue-500/40">
              <Shield className="h-6 w-6 text-blue-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">FRAUDGUARD AI</h1>
              <p className="text-xs text-slate-400">
                Credit Card Fraud Detection &amp; Decision Policy Engine
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {health ? (
              <span className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
                API Online · {health.best_model}
              </span>
            ) : (
              <span className="inline-flex items-center gap-2 rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 text-xs font-medium text-rose-300">
                <span className="h-2 w-2 rounded-full bg-rose-400" />
                API Offline
              </span>
            )}
            <button
              onClick={loadDashboard}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/70 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto flex max-w-7xl gap-2 overflow-x-auto px-4 pb-3 sm:px-6">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex shrink-0 items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                  active
                    ? 'bg-blue-600 text-white shadow-md shadow-blue-900/40'
                    : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {loading && (
          <div className="rounded-xl border border-slate-800 bg-[#0c162d] p-10 text-center text-sm text-slate-400">
            Loading FraudGuard AI analytics and model artifacts...
          </div>
        )}

        {!loading && error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-6 text-sm text-rose-200">
            {error}
          </div>
        )}

        {!loading && !error && (
          <>
            {activeTab === 'overview' && (
              <OverviewTab eda={eda} metricsData={metricsData} modelInfo={modelInfo} />
            )}
            {activeTab === 'predict' && <PredictTab samples={samples} />}
            {activeTab === 'models' && <ModelsTab metricsData={metricsData} />}
          </>
        )}
      </main>
    </div>
  );
}
