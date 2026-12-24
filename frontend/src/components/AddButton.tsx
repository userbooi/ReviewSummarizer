interface AddButtonProps {
  onClick: () => void;
  disabled?: boolean;
}

export default function AddButton({ onClick, disabled }: AddButtonProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="flex w-full items-center justify-center gap-2 rounded-2xl border-2 border-dashed border-gold px-4 py-3 font-semibold text-gold-dark transition hover:bg-gold/10 active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-50"
    >
      <span className="text-xl leading-none">+</span>
      Add another review
    </button>
  );
}
