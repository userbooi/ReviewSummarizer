// import { queryOptions } from "@tanstack/react-query"
// import { api } from "./client"

// would need if there were more endpoints, for example
// export const businessQueries = {
//     all: () => ["businesses"] as const,

//     list: () =>
//         queryOptions({
//             queryKey: [...businessQueries.all(), "list"],
//             queryFn: api.listBusinesses(),
//         }),
    
//     getBusiness: (id: number) =>
//         queryOptions({
//             queryKey: [...businessQueries.all(), id],
//             queryFn: api.getBusiness(id)
//         })
// }