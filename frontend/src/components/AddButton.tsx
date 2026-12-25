interface AddButtonProps {
  onClick: () => void;
  disabled?: boolean;
}

export default function AddButton({ onClick, disabled }: AddButtonProps) {
  return (
    // the wrapper keeps the circle centred while the button grows to full width
    <div className="flex justify-center">
      <button
        type="button"
        onClick={onClick}
        disabled={disabled}
        aria-label="Add another review"
        className="group relative flex h-16 w-16 items-center justify-center overflow-hidden rounded-[32px] border-2 border-dashed border-lime bg-surface text-lg font-semibold text-lime shadow-lg shadow-lime/10 transition-all duration-300 ease-out hover:w-full hover:rounded-[20px] hover:bg-lime/10 focus-visible:w-full focus-visible:rounded-[20px] focus-visible:bg-lime/10 focus-visible:outline-3 focus-visible:outline-offset-3 focus-visible:outline-white active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-50"
      >
        {/* shine: a lime streak that sweeps across the circle every few seconds; hidden once expanded */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 left-0 w-1/2 animate-shine bg-linear-to-r from-transparent via-lime/50 to-transparent transition-opacity duration-200 group-hover:opacity-0 group-focus-visible:opacity-0 motion-reduce:animate-none"
        />
        {/* an SVG plus sits at the exact centre; a text "+" sits low because of font metrics */}
        <svg
          aria-hidden="true"
          viewBox="0 0 24 24"
          className="h-7 w-7 shrink-0 transition-transform duration-300 group-hover:rotate-90 group-focus-visible:rotate-90"
          fill="none"
          stroke="currentColor"
          strokeWidth={2.5}
          strokeLinecap="round"
        >
          <path d="M12 5v14M5 12h14" />
        </svg>
        {/* hidden in the circle; slides open and fades in as the button widens */}
        <span
          aria-hidden="true"
          className="max-w-0 overflow-hidden whitespace-nowrap opacity-0 transition-all duration-300 ease-out group-hover:ml-3 group-hover:max-w-xs group-hover:opacity-100 group-focus-visible:ml-3 group-focus-visible:max-w-xs group-focus-visible:opacity-100"
        >
          Add another review
        </span>
      </button>
    </div>
  );
}
