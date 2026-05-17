import { useState } from 'react';
import type { ChangeEvent } from 'react';
import { Upload, CheckCircle, XCircle, FileSpreadsheet } from 'lucide-react';

interface ReconciliationResult {
  invoice: string;
  amount: number;
  currency?: string;
  status: 'Paid' | 'Pending';
  matched_transaction?: {
    date?: string;
    description?: string;
    amount?: string;
    currency?: string;
    status?: string;
  } | null;
}

const ReconciliationTab = () => {
  const [results, setResults] = useState<ReconciliationResult[]>([]);
  const [loading, setLoading] = useState(false);

  const handleBankUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setLoading(true);
    const formData = new FormData();
    formData.append('bank_csv', file);

    try {
      const response = await fetch('http://localhost:8000/reconcile', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      setResults(data);
    } catch (error) {
      console.error("Reconciliation error:", error);
    } finally {
      setLoading(false);
    }
  };

  const runDemoReconciliation = async () => {
    setLoading(true);
    try {
      const response = await fetch('http://localhost:8000/reconcile/demo', {
        method: 'POST',
      });
      const data = await response.json();
      setResults(data);
    } catch (error) {
      console.error("Demo reconciliation error:", error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="h-full flex flex-col space-y-6">
      <div className="bg-white p-8 rounded-2xl shadow-sm border border-gray-100">
        <div className="flex items-center justify-between mb-8">
          <div>
            <h3 className="text-xl font-bold text-[#0F172A]">Bank Reconciliation</h3>
            <p className="text-gray-500 text-sm mt-1">Match your uploaded invoices against bank transactions.</p>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={runDemoReconciliation}
              className="rounded-xl border border-gray-200 bg-white px-5 py-3 text-sm font-medium text-[#0F172A] transition-all hover:border-[#10B981]"
            >
              Use demo CSV
            </button>
            <label className="bg-[#10B981] text-white px-6 py-3 rounded-xl font-medium flex items-center space-x-2 cursor-pointer hover:bg-[#059669] transition-all shadow-lg shadow-emerald-500/20">
              <Upload size={18} />
              <span>Upload Bank CSV</span>
              <input type="file" className="hidden" onChange={handleBankUpload} accept=".csv" />
            </label>
          </div>
        </div>

        {loading ? (
          <div className="flex flex-col items-center justify-center py-20">
            <div className="w-12 h-12 border-4 border-[#10B981] border-t-transparent rounded-full animate-spin mb-4"></div>
            <p className="text-gray-500 font-medium">Reconciling transactions...</p>
          </div>
        ) : results.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left">
              <thead>
                <tr className="border-b border-gray-100">
                  <th className="pb-4 font-semibold text-gray-400 text-sm uppercase tracking-wider">Invoice</th>
                  <th className="pb-4 font-semibold text-gray-400 text-sm uppercase tracking-wider">Amount</th>
                  <th className="pb-4 font-semibold text-gray-400 text-sm uppercase tracking-wider">Status</th>
                  <th className="pb-4 font-semibold text-gray-400 text-sm uppercase tracking-wider">Matched transaction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-50">
                {results.map((res, i) => (
                  <tr key={i} className="hover:bg-gray-50/50 transition-colors">
                    <td className="py-4 font-medium text-[#0F172A]">{res.invoice}</td>
                    <td className="py-4 text-[#0F172A]">
                      {res.currency || 'USD'} {res.amount.toFixed(2)}
                    </td>
                    <td className="py-4">
                      {res.status === 'Paid' ? (
                        <span className="inline-flex items-center px-3 py-1 rounded-full bg-emerald-50 text-emerald-600 text-xs font-bold border border-emerald-100">
                          <CheckCircle size={12} className="mr-1" />
                          PAID
                        </span>
                      ) : (
                        <span className="inline-flex items-center px-3 py-1 rounded-full bg-amber-50 text-amber-600 text-xs font-bold border border-amber-100">
                          <XCircle size={12} className="mr-1" />
                          PENDING
                        </span>
                      )}
                    </td>
                    <td className="py-4 text-sm text-gray-500">
                      {res.matched_transaction ? (
                        <div>
                          <p className="font-medium text-[#0F172A]">{res.matched_transaction.description || 'Bank transaction'}</p>
                          <p className="text-xs text-gray-400">
                            {res.matched_transaction.date || 'No date'} · {res.matched_transaction.amount || res.amount}
                          </p>
                        </div>
                      ) : (
                        <span className="text-gray-400">No matching payment found</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center py-20 text-center border-2 border-dashed border-gray-100 rounded-2xl">
            <FileSpreadsheet size={48} className="text-gray-200 mb-4" />
            <p className="text-gray-400 max-w-xs mx-auto">Upload a bank statement CSV or use the demo CSV to verify whether invoice totals were paid.</p>
          </div>
        )}
      </div>
      
      {/* Instructions Card */}
      <div className="bg-[#0F172A] p-6 rounded-2xl text-white">
        <h4 className="font-bold mb-2">How it works</h4>
        <ul className="text-sm text-gray-400 space-y-2 list-disc list-inside">
          <li>The system extracts totals from the indexed invoices.</li>
          <li>It compares each total against the amount column in the bank CSV.</li>
          <li>Exact amount matches are marked as paid and linked to the transaction row.</li>
        </ul>
      </div>
    </div>
  );
};

export default ReconciliationTab;
