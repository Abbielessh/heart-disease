import { type RouteConfig, index, route } from "@react-router/dev/routes";

export default [
  index("routes/home.tsx"),

  // Patient routes
  route("patient/login", "routes/patient/login.tsx"),
  route("patient/signup", "routes/patient/signup.tsx"),
] satisfies RouteConfig;
