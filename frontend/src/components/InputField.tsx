// the backend rejects longer reviews (see backend/app/schemas.py)
const MAX_REVIEW_LENGTH = 5000;

interface InputFieldProps {
  index: number;
  value: string;
  onChange: (value: string) => void;
  onRemove?: () => void;
}

export default function InputField({ index, value, onChange, onRemove }: InputFieldProps) {
  const id = `review-${index}`;

  return (
    <div className="rounded-lg border-2 border-olive bg-surface pt-3 pr-3 pb-4 pl-5.5 transition focus-within:border-lime-bright focus-within:ring-3 focus-within:ring-lime/15">
      <div className="flex min-h-11 items-center justify-between">
        <label htmlFor={id} className="text-base font-bold">
          Review {index + 1}
        </label>
        {onRemove && (
          <button
            type="button"
            onClick={onRemove}
            aria-label={`Remove review ${index + 1}`}
            className="grid h-11 w-11 place-items-center rounded-md text-muted transition hover:bg-petrol focus-visible:outline-3 focus-visible:outline-white"
          >
            <svg
              aria-hidden="true"
              viewBox="0 0 24 24"
              className="h-4.5 w-4.5"
              fill="none"
              stroke="currentColor"
              strokeWidth={2.25}
              strokeLinecap="round"
            >
              <path d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        )}
      </div>
      <textarea
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={3}
        maxLength={MAX_REVIEW_LENGTH}
        placeholder="Paste or type a customer review…"
        className="block w-full resize-y bg-transparent pr-2.5 leading-[1.55] outline-none placeholder:text-[#8fa6ae]"
      />
      <p className="pr-2.5 text-right text-sm text-muted tabular-nums">
        {value.length} / {MAX_REVIEW_LENGTH.toLocaleString()} characters
      </p>
    </div>
  );
}
