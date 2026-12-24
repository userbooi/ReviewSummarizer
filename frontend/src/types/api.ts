// contains the response and request types - mirroring schema
export interface SummaryCreate {
    texts: string[];
    business_name: string;
}

export interface Summary {
    business_name: string;
    review_count: number;
    summary: string;
}

