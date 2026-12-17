import { useState } from "react";
import Chat from "./pages/Chat";

function getGuestId() {
  let guestId = localStorage.getItem("gndec_guest_id");
  if (!guestId) {
    guestId = "guest_" + Math.random().toString(36).substring(2, 10);
    localStorage.setItem("gndec_guest_id", guestId);
  }
  return guestId;
}

function getInitialSessionId() {
  const stored = sessionStorage.getItem("gndec_session_id");
  if (stored) return stored;
  const newSession = Date.now().toString();
  sessionStorage.setItem("gndec_session_id", newSession);
  return newSession;
}

export default function App() {
  const [sessionId, setSessionId] = useState(getInitialSessionId);
  const [guestId] = useState(getGuestId);

  const handleSelectSession = (id) => {
    sessionStorage.setItem("gndec_session_id", id);
    setSessionId(id);
  };

  if (!sessionId) return null;

  return (
    <Chat
      phone={guestId}
      sessionId={sessionId}
      onSelectSession={handleSelectSession}
    />
  );
}
