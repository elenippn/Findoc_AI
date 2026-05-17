import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import ChatTab from './components/ChatTab';
import ReconciliationTab from './components/ReconciliationTab';
import { FileText, MessageSquare, Table } from 'lucide-react';

interface DocumentItem {
  id: number;
  filename: string;
  created_at?: string;
}

function App() {
  const [activeTab, setActiveTab] = useState<'chat' | 'reconciliation'>('chat');
  const [documents, setDocuments] = useState<DocumentItem[]>([]);

  const fetchDocuments = async () => {
    try {
      const response = await fetch('http://localhost:8000/documents');
      const data = (await response.json()) as DocumentItem[];
      setDocuments(data);
    } catch (error) {
      console.error("Error fetching documents:", error);
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  return (
    <div className="flex h-screen bg-[#F8FAFC]">
      {/* Sidebar */}
      <Sidebar documents={documents} onUploadSuccess={fetchDocuments} />

      {/* Main Content */}
      <div className="flex-1 flex flex-col">
        {/* Top Navigation */}
        <div className="bg-white border-b border-gray-200 px-8 py-4 flex items-center justify-between">
          <div className="flex items-center space-x-6">
            <button
              onClick={() => setActiveTab('chat')}
              className={`flex items-center space-x-2 pb-4 -mb-4 border-b-2 transition-colors ${
                activeTab === 'chat' ? 'border-[#0F172A] text-[#0F172A]' : 'border-transparent text-gray-400 hover:text-gray-600'
              }`}
            >
              <MessageSquare size={20} />
              <span className="font-medium">Chat</span>
            </button>
            <button
              onClick={() => setActiveTab('reconciliation')}
              className={`flex items-center space-x-2 pb-4 -mb-4 border-b-2 transition-colors ${
                activeTab === 'reconciliation' ? 'border-[#0F172A] text-[#0F172A]' : 'border-transparent text-gray-400 hover:text-gray-600'
              }`}
            >
              <Table size={20} />
              <span className="font-medium">Reconciliation</span>
            </button>
          </div>
          <div className="flex items-center space-x-2 text-[#0F172A] font-bold text-xl">
            <FileText className="text-[#10B981]" />
            <span>FinDoc AI</span>
          </div>
        </div>

        {/* Tab Content */}
        <div className="flex-1 overflow-hidden p-8">
          {activeTab === 'chat' ? (
            <ChatTab documents={documents} />
          ) : (
            <ReconciliationTab />
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
