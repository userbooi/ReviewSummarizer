interface InputFieldProps {
  index: number;
  value: string;
  onChange: (value: string) => void;
  onRemove?: () => void;
}

export default function InputField({ index, value, onChange, onRemove }: InputFieldProps) {
  const id = `review-${index}`;

  return (
    <div className="group rounded-2xl border-2 border-gold bg-white/70 p-4 shadow-sm transition focus-within:shadow-md focus-within:ring-4 focus-within:ring-gold/20">
      <div className="mb-2 flex items-center justify-between">
        <label htmlFor={id} className="text-sm font-semibold tracking-wide text-gold-dark uppercase">
          Review {index + 1}
        </label>
        {onRemove && (
          <button
            type="button"
            onClick={onRemove}
            aria-label={`Remove review ${index + 1}`}
            className="rounded-full px-2 text-lg leading-none text-gold-dark/60 transition hover:bg-gold/10 hover:text-gold-dark"
          >
            ×
          </button>
        )}
      </div>
      <textarea
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={4}
        placeholder="Paste or type a customer review…"
        className="w-full resize-y bg-transparent text-base leading-relaxed outline-none placeholder:text-ink/40"
      />
      <p className="mt-1 text-right text-xs text-ink/40">{value.length} characters</p>
    </div>
  );
}
