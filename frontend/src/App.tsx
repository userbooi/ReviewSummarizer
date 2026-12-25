import { BrowserRouter, Routes, Route } from "react-router";
import MainPage from "./pages/MainPage";
import { Analytics } from '@vercel/analytics/react'

function App() {
  return (
    <>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<MainPage />} />
        </Routes>
      </BrowserRouter>
      <Analytics />
    </>
  );
}

export default App;
