import { Navigate, Route, Routes, useLocation, useParams } from "react-router-dom";
import { REDIRECTS } from "./areas";
import { ToastProvider } from "./motion";
import { SessionProvider } from "./session";
import { AppShell, RequireRole } from "./shell";
import PublicLayout from "./pages/public/PublicLayout";
import HomePage from "./pages/public/Home";
import { ForgotPasswordPage, ResetPasswordPage, SignInPage, SignUpPage } from "./pages/public/Auth";
import AlertsPage from "./pages/AlertsPage";
import LiveWall from "./pages/LiveWall";
import { InsightsLanding, InvestigateLanding, MonitorLanding } from "./pages/AreaLanding";
import CameraPage from "./pages/CameraPage";
import EventsPage from "./pages/EventsPage";
import WatchlistPage from "./pages/WatchlistPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import ClassesPage from "./pages/ClassesPage";
import ClassDetailPage from "./pages/ClassDetailPage";
import LabelQualityPage from "./pages/LabelQualityPage";
import LabelReleasesPage from "./pages/LabelReleasesPage";
import CasesPage from "./pages/Cases";
import CasePage from "./pages/CasePage";
import EventPage from "./pages/EventPage";
import AskPage from "./pages/Ask";
import SearchPage, { PhotoSearchPage } from "./pages/Search";
import PeoplePage from "./pages/People";
import IdentityPage from "./pages/Identity";
import ReplayPage from "./pages/ReplayPage";
import ActivityPage from "./pages/Activity";
import LabelLanding from "./pages/Work";
import ReviewPage from "./pages/Review";
import AdjudicatePage from "./pages/Adjudicate";
import ProfilePage from "./pages/Profile";
import OverviewPage from "./pages/admin/Overview";
import UsersPage from "./pages/admin/Users";
import RegistryPage from "./pages/admin/Registry";
import EvalPage from "./pages/admin/Eval";
import TrainingPage from "./pages/admin/Training";
import SystemPage from "./pages/admin/System";
import ConcealingPage from "./pages/admin/Concealing";
import AnnotationAdminPage from "./pages/admin/Annotation";
import PipelinePage from "./pages/admin/Pipeline";
import AlertRulesPage from "./pages/AlertRulesPage";
import ResultsPage from "./pages/ResultsPage";
import SitesPage from "./pages/admin/SitesPage";
import DataPage from "./pages/admin/DataPage";
import AuditPage from "./pages/admin/AuditPage";
import NotificationsPage from "./pages/NotificationsPage";


function NotFound() {
  return (
    <div className="page narrow">
      <h1>Page not found</h1>
      <p className="muted">The address may be old. Use the menu to open a screen.</p>
    </div>
  );
}

// An old address sends the browser to its new place, carrying its parameters and query string.
function Redirect({ to }: { to: string }) {
  const params = useParams();
  const { search, hash } = useLocation();
  const path = to.replace(/:([A-Za-z]+)/g, (_, k: string) => encodeURIComponent(params[k] ?? ""));
  return <Navigate to={`${path}${search}${hash}`} replace />;
}

const operator = (el: JSX.Element) => <RequireRole roles={["operator"]}>{el}</RequireRole>;
const annotator = (el: JSX.Element) => <RequireRole roles={["annotator"]}>{el}</RequireRole>;
const adjudicator = (el: JSX.Element) => <RequireRole roles={["adjudicator"]}>{el}</RequireRole>;
const labeller = (el: JSX.Element) => <RequireRole roles={["annotator", "adjudicator"]}>{el}</RequireRole>;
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
            <Route path="/monitor" element={operator(<MonitorLanding />)} />
            <Route path="/monitor/live" element={operator(<LiveWall />)} />
            <Route path="/monitor/alerts" element={operator(<AlertsPage />)} />
            <Route path="/monitor/cameras/:id" element={operator(<CameraPage />)} />
            <Route path="/investigate" element={operator(<InvestigateLanding />)} />
            <Route path="/investigate/cases" element={operator(<CasesPage />)} />
            <Route path="/investigate/cases/:id" element={operator(<CasePage />)} />
            <Route path="/investigate/events" element={operator(<EventsPage />)} />
            <Route path="/investigate/events/:id" element={operator(<EventPage />)} />
            <Route path="/investigate/people" element={operator(<PeoplePage />)} />
            <Route path="/investigate/people/:gid" element={operator(<IdentityPage />)} />
            <Route path="/investigate/people/:gid/replay" element={operator(<ReplayPage />)} />
            <Route path="/investigate/search" element={operator(<SearchPage />)} />
            <Route path="/investigate/photo-search" element={actor(<PhotoSearchPage />)} />
            <Route path="/investigate/watchlist" element={actor(<WatchlistPage />)} />
            <Route path="/investigate/ask" element={actor(<AskPage />)} />
            <Route path="/insights" element={operator(<InsightsLanding />)} />
            <Route path="/insights/analytics" element={operator(<AnalyticsPage />)} />
            <Route path="/insights/classes" element={operator(<ClassesPage />)} />
            <Route path="/insights/classes/:room/:start" element={operator(<ClassDetailPage />)} />
            <Route path="/insights/activity" element={operator(<ActivityPage />)} />
            <Route path="/insights/attire" element={admin(<ConcealingPage />)} />
            <Route path="/label" element={labeller(<LabelLanding />)} />
            <Route path="/label/review" element={annotator(<ReviewPage />)} />
            <Route path="/label/adjudicate" element={adjudicator(<AdjudicatePage />)} />
            <Route path="/label/studies" element={admin(<AnnotationAdminPage />)} />
            <Route path="/label/releases" element={admin(<LabelReleasesPage />)} />
            <Route path="/label/quality" element={admin(<LabelQualityPage />)} />
            <Route path="/admin" element={admin(<OverviewPage />)} />
            <Route path="/admin/users" element={accounts(<UsersPage />)} />
            <Route path="/admin/models" element={admin(<RegistryPage />)} />
            <Route path="/admin/training" element={admin(<TrainingPage />)} />
            <Route path="/admin/evaluation" element={admin(<EvalPage />)} />
            <Route path="/admin/evaluation/:runId" element={admin(<EvalPage />)} />
            <Route path="/admin/technical/pipeline" element={admin(<PipelinePage />)} />
            <Route path="/admin/system" element={admin(<SystemPage />)} />
            <Route path="/admin/rules" element={admin(<AlertRulesPage />)} />
            <Route path="/admin/results" element={admin(<ResultsPage />)} />
            <Route path="/admin/sites" element={admin(<SitesPage />)} />
            <Route path="/admin/data" element={admin(<DataPage />)} />
            <Route path="/admin/audit" element={admin(<AuditPage />)} />
            <Route path="/profile" element={<ProfilePage />} />
            <Route path="/profile/notifications" element={<NotificationsPage />} />
            {REDIRECTS.map(([from, to]) => (
              <Route key={from} path={from} element={<Redirect to={to} />} />
            ))}
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </ToastProvider>
    </SessionProvider>
  );
}
