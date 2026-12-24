// CLI probe for the regex engine: reads a request file and prints one result line per request.
// Used by test_regex.py, which produces the same lines with Python's re / regex and compares.
//
// Strings are hex-encoded UTF-8 ("-" = empty). Request lines:
//   P <id> <flags> <hexpattern>              compile; prints "P <id> OK <groups>" or "P <id> ERR"
//   O <id> <op> <arg> <hexstr> [<hexrepl>]   run an operation:
//        S search(pos=arg)  M match(pos=arg)  F fullmatch  I finditer
//        T sub(template=hexrepl, count=arg)  C sub(callback "<"+group0+">", count=arg)
//        X split(maxsplit=arg)
//   B <id> <op> <iters> <hexstr>             time an operation, prints "B <ns per call>"
//   K <iters> <flags> <hexpattern>           time construction, prints "B <ns per call>"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../../src/fe/regex.h"
#include "../../src/fe/unicode.h"

using namespace bb::fe;

static std::string unhex(const std::string& h) {
  if (h == "-") return "";
  std::string out;
  for (size_t i = 0; i + 1 < h.size(); i += 2) out += (char)std::stoi(h.substr(i, 2), nullptr, 16);
  return out;
}
static std::string hex(const std::string& s) {
  if (s.empty()) return "-";
  static const char* d = "0123456789abcdef";
  std::string out;
  for (unsigned char c : s) {
    out += d[c >> 4];
    out += d[c & 15];
  }
  return out;
}
static std::string hexu(U32V s) { return hex(to_utf8(s)); }

static std::string spans(const Match& m) {
  std::string out;
  for (auto& sp : m.spans) out += " " + std::to_string(sp.first) + " " + std::to_string(sp.second);
  return out;
}

static std::string run(const Regex& re, char op, long arg, const U32& s, const U32& repl) {
  switch (op) {
    case 'S': {
      Match m = re.search(s, (size_t)arg);
      return m ? "Y" + spans(m) : "N";
    }
    case 'M': {
      Match m = re.match(s, (size_t)arg);
      return m ? "Y" + spans(m) : "N";
    }
    case 'F': {
      Match m = re.fullmatch(s);
      return m ? "Y" + spans(m) : "N";
    }
    case 'I': {
      auto v = re.finditer(s);
      std::string out = "I " + std::to_string(v.size());
      for (auto& m : v) out += ";" + spans(m);
      return out;
    }
    case 'T':
      return hexu(re.sub(s, U32V(repl), (int)arg));
    case 'C':
      return hexu(re.sub(
          s, [&](const Match& m) { return U"<" + m.group(s) + U">"; }, (int)arg));
    case 'X': {
      std::vector<bool> unset;
      auto v = re.split(s, (int)arg, &unset);
      std::string out = "X " + std::to_string(v.size());
      for (size_t i = 0; i < v.size(); i++) out += " " + (unset[i] ? std::string("~") : hexu(v[i]));
      return out;
    }
  }
  return "?";
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: regex_probe REQUESTS\n");
    return 2;
  }
  std::ifstream in(argv[1]);
  std::map<std::string, Regex> res;
  std::string line;
  std::string out;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string kind;
    ls >> kind;
    if (kind == "P") {
      std::string id, hp;
      int flags;
      ls >> id >> flags >> hp;
      try {
        res[id] = Regex(unhex(hp), flags);
        out += "P " + id + " OK " + std::to_string(res[id].groups()) + "\n";
      } catch (const std::exception& e) {
        out += "P " + id + " ERR\n";
        std::fprintf(stderr, "compile %s: %s\n", id.c_str(), e.what());
      }
    } else if (kind == "O") {
      std::string id, op, hs, hr;
      long arg;
      ls >> id >> op >> arg >> hs >> hr;
      auto it = res.find(id);
      if (it == res.end()) {
        out += "NOPAT\n";
        continue;
      }
      U32 s = from_utf8(unhex(hs));
      U32 r = from_utf8(unhex(hr.empty() ? "-" : hr));
      try {
        out += run(it->second, op[0], arg, s, r) + "\n";
      } catch (const std::exception& e) {
        out += "EXC\n";
      }
    } else if (kind == "K") {
      // K <iters> <flags> <hexpattern>: time construction
      long iters;
      int flags;
      std::string hp;
      ls >> iters >> flags >> hp;
      std::string pat = unhex(hp);
      auto t0 = std::chrono::steady_clock::now();
      int g = 0;
      for (long k = 0; k < iters; k++) g += Regex(pat, flags).groups();
      auto t1 = std::chrono::steady_clock::now();
      char buf[64];
      std::snprintf(buf, sizeof buf, "B %.1f %d\n",
                    std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)iters, g % 7);
      out += buf;
    } else if (kind == "B") {
      std::string id, op, hs;
      long iters;
      ls >> id >> op >> iters >> hs;
      auto it = res.find(id);
      if (it == res.end()) {
        out += "NOPAT\n";
        continue;
      }
      U32 s = from_utf8(unhex(hs));
      const Regex& re = it->second;
      U32 r = U"[\\g<0>]";
      size_t sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (long k = 0; k < iters; k++) {
        switch (op[0]) {
          case 'S': sink += re.search(s).ok; break;
          case 'M': sink += re.match(s).ok; break;
          case 'I': sink += re.finditer(s).size(); break;
          case 'T': sink += re.sub(s, U32V(r)).size(); break;
          case 'X': sink += re.split(s).size(); break;
        }
      }
      auto t1 = std::chrono::steady_clock::now();
      double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / (double)iters;
      char buf[64];
      std::snprintf(buf, sizeof buf, "B %.1f %zu\n", ns, sink % 7);
      out += buf;
    }
  }
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}
