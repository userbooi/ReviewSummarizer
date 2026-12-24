import { useState, type SubmitEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api/client";
import type { SummaryCreate } from "../types/api";
import AddButton from "../components/AddButton";
import InputField from "../components/InputField";

// the model ignores business_name, so any name works
const BUSINESS_NAMES = [
  "The Golden Porcelain",
  "Maple & Crumb",
  "Street Café",
  "Sunny Side Up",
  "Copper Wire Co.",
];

interface Review {
  id: number;
  text: string;
}

let nextId = 0;
const newReview = (): Review => ({ id: nextId++, text: "" });

export default function MainPage() {
  const [reviews, setReviews] = useState<Review[]>(() => [newReview(), newReview()]);

  const summarize = useMutation({
    mutationFn: (data: SummaryCreate) => api.getSummary(data),
  });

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
    <main className="mx-auto max-w-3xl px-5 py-14">
      <header className="mb-10 rounded-3xl border-2 border-gold bg-cream-dark/60 px-8 py-10 text-center shadow-sm">
        <h1 className="font-display text-5xl font-bold tracking-tight text-ink">
          Distill<span className="text-gold">.</span>
        </h1>
        <p className="mx-auto mt-4 max-w-xl text-lg leading-relaxed text-ink/70">
          Drop in a pile of customer reviews and get back one clear summary: what people
          love, what they complain about, and the overall verdict.
        </p>
      </header>

      <form onSubmit={handleSubmit} className="space-y-4">
        {reviews.map((r, i) => (
          <InputField
            key={r.id}
            index={i}
            value={r.text}
            onChange={(text) => updateReview(r.id, text)}
            onRemove={reviews.length > 1 ? () => removeReview(r.id) : undefined}
          />
        ))}

        <AddButton onClick={() => setReviews((rs) => [...rs, newReview()])} />

        <div className="flex items-center justify-between gap-4 pt-4">
          <p className="text-sm text-ink/60">
            {filled.length} review{filled.length === 1 ? "" : "s"} ready
          </p>
          <button
            type="submit"
            disabled={filled.length === 0 || summarize.isPending}
            className="rounded-2xl border-2 border-gold-dark bg-gold px-8 py-3 font-semibold text-white shadow-md transition hover:bg-gold-dark active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50"
          >
            {summarize.isPending ? "Summarizing…" : "Summarize reviews"}
          </button>
        </div>
      </form>

      <section aria-live="polite" className="mt-10">
        {summarize.isPending && (
          <div className="flex items-center gap-3 rounded-2xl border-2 border-gold/50 bg-white/60 p-6 text-ink/70">
            <span className="h-5 w-5 animate-spin rounded-full border-2 border-gold border-t-transparent" />
            Reading {filled.length} reviews… this can take up to a minute.
          </div>
        )}

        {summarize.isError && (
          <div className="rounded-2xl border-2 border-red-700/60 bg-red-50 p-6 text-red-900">
            <p className="font-semibold">Something went wrong</p>
            <p className="mt-1 text-sm">{summarize.error.message}</p>
          </div>
        )}

        {summarize.isSuccess && (
          <article className="rounded-3xl border-2 border-gold bg-white p-8 shadow-md">
            <p className="text-sm font-semibold tracking-wide text-gold-dark uppercase">
              Summary of {summarize.data.review_count} review
              {summarize.data.review_count === 1 ? "" : "s"}
            </p>
            <p className="mt-4 font-display text-lg leading-relaxed whitespace-pre-line">
              {summarize.data.summary}
            </p>
          </article>
        )}
      </section>
    </main>
  );
}
