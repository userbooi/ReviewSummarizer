import { Client } from "@gradio/client";
import type { SummaryCreate, Summary } from "../types/api";

// Two backends with the same request limits:
// - VITE_SPACE_ID ("user/space-name"): the Hugging Face ZeroGPU Space, called through Gradio's client (production)
// - VITE_API_URL ("http://localhost:8000/api/v1"): the FastAPI backend (local development)
const SPACE_ID = import.meta.env.VITE_SPACE_ID;
const API_URL = import.meta.env.VITE_API_URL;

// {} RequestInit means GET
async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
    const res = await fetch(`${API_URL}${path}`, {
        ...options,
        headers: { "Content-Type": "application/json", ...options.headers },
    });

    // check the fetch - fetch doesn't throw 404 or 500
    if (!res.ok) {
        const body = await res.json().catch(() => null);
        // FastAPI sends a string for HTTP errors and a list of problems for validation errors (422)
        const detail =
            typeof body?.detail === "string" ? body.detail
            : Array.isArray(body?.detail) && body.detail[0]?.msg ? body.detail[0].msg
            : `Request failed (${res.status})`;
        throw new Error(detail);
    }

    if (res.status === 204) return undefined as T;
    return res.json() as Promise<T>;
}

// connect once and reuse it: connecting fetches the Space's config, and wakes the Space if it's asleep
let spaceClient: Promise<Client> | null = null;
function getSpaceClient(): Promise<Client> {
    spaceClient ??= Client.connect(SPACE_ID).catch((err) => {
        spaceClient = null; // let the next attempt retry
        throw err;
    });
    return spaceClient;
}

async function summarizeOnSpace(data: SummaryCreate): Promise<Summary> {
    const client = await getSpaceClient();
    try {
        // the Space's "/summarize" endpoint returns { review_count, summary }
        const result = await client.predict("/summarize", { texts: data.texts });
        const [output] = result.data as [{ review_count: number; summary: string }];
        return { business_name: data.business_name, ...output };
    } catch (err) {
        // Gradio rejects with a status object; its message holds the gr.Error text
        const message = (err as { message?: string })?.message;
        throw new Error(message || "The summarizer is unavailable right now. Please try again.");
    }
}

export const api = {
  getSummary: (data: SummaryCreate) =>
    SPACE_ID
      ? summarizeOnSpace(data)
      : request<Summary>(
            "/summarize",
            {
                method:"POST",
                body: JSON.stringify(data),
            }
        )
};
