import { Navigate, Route, Routes } from "react-router-dom";
import { ToastProvider } from "./motion";
import { SessionProvider } from "./session";
import { AppShell, RequireRole } from "./shell";
import PublicLayout from "./pages/public/PublicLayout";
import HomePage from "./pages/public/Home";
import { ForgotPasswordPage, ResetPasswordPage, SignInPage, SignUpPage } from "./pages/public/Auth";
import LiveWall from "./pages/LiveWall";
import CasesPage from "./pages/Cases";
import CasePage from "./pages/CasePage";
import EventPage from "./pages/EventPage";
import AskPage from "./pages/Ask";
import SearchPage from "./pages/Search";
import PeoplePage from "./pages/People";
import IdentityPage from "./pages/Identity";
import ActivityPage from "./pages/Activity";
import WorkPage from "./pages/Work";
import ReviewPage from "./pages/Review";
import AdjudicatePage from "./pages/Adjudicate";
import ProfilePage from "./pages/Profile";
import AdminLayout from "./pages/admin/AdminLayout";
import OverviewPage from "./pages/admin/Overview";
import UsersPage from "./pages/admin/Users";
import RegistryPage from "./pages/admin/Registry";
import EvalPage from "./pages/admin/Eval";
import TrainingPage from "./pages/admin/Training";
import SystemPage from "./pages/admin/System";
import ConcealingPage from "./pages/admin/Concealing";
import AnnotationAdminPage from "./pages/admin/Annotation";
import PipelinePage from "./pages/admin/Pipeline";


function NotFound() {
  return (
    <div className="page narrow">
      <h1>Page not found</h1>
      <p className="muted">The address may be old. Use the menu to open a screen.</p>
    </div>
  );
}

const operator = (el: JSX.Element) => <RequireRole roles={["operator"]}>{el}</RequireRole>;
const annotator = (el: JSX.Element) => <RequireRole roles={["annotator"]}>{el}</RequireRole>;
const adjudicator = (el: JSX.Element) => <RequireRole roles={["adjudicator"]}>{el}</RequireRole>;
const admin = (el: JSX.Element) => <RequireRole roles={["admin"]}>{el}</RequireRole>;
const accounts = (el: JSX.Element) => <RequireRole roles={["admin"]} accounts>{el}</RequireRole>;
const actor = (el: JSX.Element) => <RequireRole roles={["operator"]} act>{el}</RequireRole>;

export default function App() {
  return (
    <SessionProvider>
      <ToastProvider>
        <Routes>
          <Route element={<PublicLayout />}>
            <Route path="/" element={<HomePage />} />
            <Route path="/signin" element={<SignInPage />} />
            <Route path="/signup" element={<SignUpPage />} />
            <Route path="/forgot-password" element={<ForgotPasswordPage />} />
            <Route path="/reset-password" element={<ResetPasswordPage />} />
          </Route>
          <Route element={<AppShell />}>
            <Route path="/live" element={operator(<LiveWall />)} />
            <Route path="/cases" element={operator(<CasesPage />)} />
            <Route path="/cases/:id" element={operator(<CasePage />)} />
            <Route path="/events/:id" element={operator(<EventPage />)} />
            <Route path="/search" element={operator(<SearchPage />)} />
            <Route path="/ask" element={actor(<AskPage />)} />
            <Route path="/people" element={operator(<PeoplePage />)} />
            <Route path="/people/:gid" element={operator(<IdentityPage />)} />
            <Route path="/activity" element={operator(<ActivityPage />)} />
            <Route path="/work" element={annotator(<WorkPage />)} />
            <Route path="/review" element={annotator(<ReviewPage />)} />
            <Route path="/adjudicate" element={adjudicator(<AdjudicatePage />)} />
            <Route path="/profile" element={<ProfilePage />} />
            <Route path="/admin" element={admin(<AdminLayout />)}>
              <Route index element={<Navigate to="overview" replace />} />
              <Route path="overview" element={<OverviewPage />} />
              <Route path="users" element={accounts(<UsersPage />)} />
              <Route path="registry" element={<RegistryPage />} />
              <Route path="training" element={<TrainingPage />} />
              <Route path="eval" element={<EvalPage />} />
              <Route path="eval/:runId" element={<EvalPage />} />
              <Route path="annotation" element={<AnnotationAdminPage />} />
              <Route path="pipeline" element={<PipelinePage />} />
              <Route path="attire" element={<ConcealingPage />} />
              <Route path="system" element={<SystemPage />} />
            </Route>
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </ToastProvider>
    </SessionProvider>
  );
}
