import type { SummaryCreate, Summary } from "../types/api";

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
        const detail = typeof body?.detail === "string" ? body.detail : `Request failed (${res.status})`;
        throw new Error(detail);
    }

    if (res.status === 204) return undefined as T;
    return res.json() as Promise<T>;
}

export const api = {
  getSummary: (data: SummaryCreate) => 
    request<Summary>(
        "/summarize",
        {
            method:"POST",
            body: JSON.stringify(data),
        }
    )
};
