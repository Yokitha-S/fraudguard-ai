const API_BASE = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // ignore parse error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  baseUrl: API_BASE,
  getHealth: () => request('/health'),
  getEda: () => request('/eda'),
  getMetrics: () => request('/metrics'),
  getModelInfo: () => request('/model-info'),
  getSampleTransactions: () => request('/sample-transactions'),
  predictSingle: (transactionId, features) =>
    request(`/predict?transaction_id=${encodeURIComponent(transactionId)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(features),
    }),
  predictBatch: (file) => {
    const formData = new FormData();
    formData.append('file', file);
    return request('/predict/batch', {
      method: 'POST',
      body: formData,
    });
  },
};
