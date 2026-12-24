// contains the response and request types - mirroring schema
export interface SummaryCreate {
    texts: string[];
    businessName: string;
}

export interface Summary {
    business_name: string;
    review_count: number;
    summary: string;
}

