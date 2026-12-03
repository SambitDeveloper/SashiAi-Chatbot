import React, { useEffect } from 'react';
import { SendHorizontal, Square, X } from 'lucide-react';

interface ChatComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  running: boolean;
  stopping: boolean;
}

/**
 * The message field and its button. While a question is being answered the field stays editable (the next question
 * can be typed) and the button is Stop; Esc stops too. One question runs at a time: Enter does not send while one runs.
 */
export const ChatComposer: React.FC<ChatComposerProps> = ({ value, onChange, onSend, onStop, running, stopping }) => {
  useEffect(() => {
    if (!running) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onStop();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [running, onStop]);

  return (
    <form
      onSubmit={e => {
        e.preventDefault();
        if (!running) onSend();
      }}
      className="max-w-6xl mx-auto"
    >
      {/* Rounded message field with the send / stop button inside it */}
      <div className="relative flex items-center bg-white border border-brand-100 rounded-full shadow-float focus-within:border-brand-500 focus-within:ring-4 focus-within:ring-brand-100 transition-all">
        <input
          id="chat-input"
          type="text"
          value={value}
          onChange={e => onChange(e.target.value)}
          placeholder={running ? 'Type your next question…' : 'Type your message… e.g. active residents of Nurse Sarah Jenkins in memory care'}
          maxLength={500}
          aria-label="Your question"
          className="flex-1 min-w-0 pl-6 pr-2 py-3.5 bg-transparent rounded-full text-sm text-slate-800 placeholder-slate-400 focus:outline-none"
        />
        {value.trim() && (
          <button
            type="button"
            onClick={() => onChange('')}
            className="shrink-0 w-8 h-8 mr-1 rounded-full flex items-center justify-center text-slate-400 hover:text-slate-600 hover:bg-slate-100 transition-colors cursor-pointer"
            title="Clear"
            aria-label="Clear the message"
          >
            <X className="w-4 h-4" />
          </button>
        )}
        {running ? (
          <button
            type="button"
            onClick={onStop}
            disabled={stopping}
            className="shrink-0 w-11 h-11 mr-1.5 rounded-full bg-navy-900 text-white flex items-center justify-center shadow-bubble hover:brightness-125 transition disabled:opacity-50 disabled:cursor-wait cursor-pointer"
            title={stopping ? 'Stopping…' : 'Stop (Esc)'}
            aria-label="Stop"
          >
            <Square className="w-4 h-4" fill="currentColor" />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!value.trim()}
            className="shrink-0 w-11 h-11 mr-1.5 rounded-full bg-gradient-to-br from-brand-500 to-brand-700 text-white flex items-center justify-center shadow-bubble hover:brightness-110 transition disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
            title="Send"
            aria-label="Send"
          >
            <SendHorizontal className="w-5 h-5" />
          </button>
        )}
      </div>
    </form>
  );
};
