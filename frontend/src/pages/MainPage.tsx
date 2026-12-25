import { useEffect, useRef, useState, type SubmitEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api/client";
import type { SummaryCreate } from "../types/api";
import AddButton from "../components/AddButton";
import InputField from "../components/InputField";
import VerdictArt from "../components/VerdictArt";

// the backend accepts at most this many reviews per request (see backend/app/schemas.py)
const MAX_REVIEWS = 45;

// the model ignores business_name, so any name works
const BUSINESS_NAMES = [
  "The Golden Porcelain",
  "Maple & Crumb",
  "Street Café",
  "Sunny Side Up",
  "Copper Wire Co.",
];

const HEADING = "text-2xl leading-[1.25] font-semibold tracking-[-0.015em]";

const CONTAINER = "mx-auto max-w-[1240px] px-[clamp(16px,3vw,40px)]";

interface Review {
  id: number;
  text: string;
}

let nextId = 0;
const countLabel = (n: number) => `${n} review${n === 1 ? "" : "s"}`;

const newReview = (): Review => ({ id: nextId++, text: "" });

export default function MainPage() {
  const [reviews, setReviews] = useState<Review[]>(() => [newReview(), newReview()]);

  const summarize = useMutation({
    mutationFn: (data: SummaryCreate) => api.getSummary(data),
  });

  // bring the summary panel into view when loading starts, and again when the summary or error
  // appears; on wide screens it is already beside the reviews, so nothing moves
  const panelRef = useRef<HTMLElement>(null);
  useEffect(() => {
    if (summarize.status === "idle") return;
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    panelRef.current?.scrollIntoView({ block: "nearest", behavior: reduceMotion ? "auto" : "smooth" });
  }, [summarize.status]);

  const filled = reviews.map((r) => r.text.trim()).filter(Boolean);

  const updateReview = (id: number, text: string) =>
    setReviews((rs) => rs.map((r) => (r.id === id ? { ...r, text } : r)));

  const removeReview = (id: number) => setReviews((rs) => rs.filter((r) => r.id !== id));

  const handleSubmit = (e: SubmitEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (filled.length === 0) return;
    summarize.mutate({
      texts: filled,
      business_name: BUSINESS_NAMES[Math.floor(Math.random() * BUSINESS_NAMES.length)],
    });
  };

  return (
    <main>
      {/* full-bleed band flush with the top; its content lines up with the cards below */}
      <header className="border-b-2 border-lime bg-petrol">
        <div className={`${CONTAINER} flex flex-col gap-3 py-5 md:flex-row md:items-center md:gap-10`}>
          <div className="min-w-0 flex-1">
            <h1 className="font-display text-[clamp(46px,7.5vw,92px)] leading-none tracking-[-0.02em] text-white">
              Verdikt<span className="text-lime">.</span>
            </h1>
            <p className="mt-2.5 max-w-[480px] text-sm leading-normal text-[#d3e2e5]">
              Tired of reading through reviews? Drop in a bunch and the model will get right to summarizing. All
              that is left for you to do is read the result.
            </p>
          </div>
          <VerdictArt className="h-auto w-60 shrink-0 md:w-[48%]" />
        </div>
      </header>

      <form
        onSubmit={handleSubmit}
        className={`${CONTAINER} grid items-start gap-x-8 gap-y-10 py-10 lg:grid-cols-[minmax(0,1fr)_380px]`}
      >
        <section aria-label="Reviews" className="min-w-0 space-y-4">
          <h2 className={HEADING}>Your reviews</h2>

          {reviews.map((r, i) => (
            <InputField
              key={r.id}
              index={i}
              value={r.text}
              onChange={(text) => updateReview(r.id, text)}
              onRemove={reviews.length > 1 ? () => removeReview(r.id) : undefined}
            />
          ))}

          <AddButton
            onClick={() => setReviews((rs) => [...rs, newReview()])}
            disabled={reviews.length >= MAX_REVIEWS}
          />
          {reviews.length >= MAX_REVIEWS && (
            <p className="text-center text-sm text-muted">That's the maximum of {MAX_REVIEWS} reviews.</p>
          )}
        </section>

        {/* stays in view beside a long list of reviews; a long summary scrolls inside it */}
        <section
          ref={panelRef}
          aria-label="Summary"
          className={`flex min-h-[440px] min-w-0 scroll-my-6 flex-col gap-6 rounded-lg border-2 border-olive p-7 transition-colors duration-300 lg:sticky lg:top-6 lg:max-h-[calc(100dvh-3rem)] ${
            summarize.isSuccess ? "bg-petrol" : "bg-surface"
          }`}
        >
          <div aria-live="polite" className="min-h-0 flex-1 space-y-3.5 overflow-y-auto">
            {summarize.isIdle && (
              <>
                <h2 className={HEADING}>The verdict</h2>
                <p className="text-muted">Your summary will appear here.</p>
              </>
            )}

            {summarize.isPending && (
              <>
                <span className="block h-9 w-9 animate-spin rounded-full border-4 border-[#22363d] border-t-lime motion-reduce:animate-none" />
                <h2 className={HEADING}>Reading {countLabel(summarize.variables.texts.length)}…</h2>
                <p className="text-muted">This can take up to a minute.</p>
              </>
            )}

            {summarize.isError && (
              <>
                <h2 className={`${HEADING} text-[#ff9c9c]`}>Something went wrong</h2>
                <p className="break-words">{summarize.error.message}</p>
              </>
            )}

            {summarize.isSuccess && (
              <>
                <h2 className="text-base font-bold text-lime">
                  Summary of {countLabel(summarize.data.review_count)}
                </h2>
                <p className="text-xl leading-[1.5] font-medium break-words whitespace-pre-line">
                  {summarize.data.summary}
                </p>
              </>
            )}
          </div>

          <div className="space-y-3.5">
            <p className="text-base font-medium">{countLabel(filled.length)} ready</p>
            <button
              type="submit"
              disabled={filled.length === 0 || summarize.isPending}
              className="min-h-15 w-full rounded-md bg-ice px-6 text-lg font-semibold text-[#0a1d22] transition hover:bg-ice-light focus-visible:outline-3 focus-visible:outline-offset-3 focus-visible:outline-white active:scale-[0.98] disabled:scale-100 disabled:cursor-not-allowed disabled:bg-[#22363d] disabled:text-muted"
            >
              {summarize.isPending ? "Summarizing…" : "Summarize reviews"}
            </button>
          </div>
        </section>
      </form>
    </main>
  );
}
