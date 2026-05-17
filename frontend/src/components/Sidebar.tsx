import { useState } from 'react';
import type { ChangeEvent } from 'react';
import { Upload, FileText, Calendar } from 'lucide-react';

interface DocumentItem {
  id: number;
  filename: string;
  created_at?: string;
}

interface SidebarProps {
  documents: DocumentItem[];
  onUploadSuccess: () => void;
}

const Sidebar = ({ documents, onUploadSuccess }: SidebarProps) => {
  const [uploading, setUploading] = useState(false);

  const handleFileUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setUploading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData,
      });
      if (response.ok) {
        onUploadSuccess();
      }
    } catch (error) {
      console.error("Upload error:", error);
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="w-80 bg-[#0F172A] text-white flex flex-col h-full border-r border-gray-800">
      <div className="p-6">
        <h2 className="text-xl font-bold mb-6 flex items-center space-x-2">
          <FileText className="text-[#10B981]" />
          <span>Indexed documents</span>
        </h2>

        <label className={`
          border-2 border-dashed border-gray-600 rounded-xl p-6 text-center 
          cursor-pointer hover:border-[#10B981] hover:bg-gray-800/50 transition-all
          ${uploading ? 'opacity-50 pointer-events-none' : ''}
        `}>
          <input type="file" className="hidden" onChange={handleFileUpload} accept=".pdf,.jpg,.jpeg,.png" />
          <Upload className="mx-auto mb-2 text-gray-400" />
          <p className="text-sm font-medium">Upload invoice or receipt</p>
          <p className="text-xs text-gray-500 mt-1">PDF, JPG, JPEG, or PNG</p>
          {uploading && <div className="mt-2 text-xs text-[#10B981] animate-pulse">Indexing document...</div>}
        </label>
      </div>

      {/* Document List */}
      <div className="flex-1 overflow-y-auto px-4 pb-6">
        <div className="space-y-2">
          {documents.length === 0 ? (
            <div className="text-center py-10">
              <p className="text-gray-500 text-sm">No indexed documents yet</p>
            </div>
          ) : (
            documents.map((doc) => (
              <div key={doc.id} className="bg-gray-800/30 rounded-lg p-3 hover:bg-gray-800/50 transition-colors border border-gray-700/50">
                <div className="flex items-start space-x-3">
                  <div className="p-2 bg-gray-700 rounded-md">
                    <FileText size={16} className="text-gray-300" />
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium truncate" title={doc.filename}>{doc.filename}</p>
                    <div className="flex items-center text-[10px] text-gray-500 mt-1">
                      <Calendar size={10} className="mr-1" />
                      {doc.created_at ? new Date(doc.created_at).toLocaleDateString() : 'Indexed'}
                    </div>
                  </div>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};

export default Sidebar;
