"""
Knowledge Graph RAG — Neo4j graph traversal + OpenAI generation.
Builds a graph of Employees, Skills, Courses, Roles, Departments.
Answers relationship-based questions by traversing the graph.
"""

import time
import re
from typing import Optional
from neo4j import GraphDatabase
from openai import OpenAI


# ── Graph schema: node types and relationship types ───────────────
SCHEMA = """
Node types:
- Employee {name, role, department, experience_years}
- Skill     {name, domain, description}
- Course    {title, duration_hours, mode, cost_inr, provider}
- Role      {title, level, department}
- Department {name}

Relationship types:
- (Employee)-[:HAS_SKILL {level}]->(Skill)
- (Employee)-[:MISSING_SKILL]->(Skill)
- (Employee)-[:COMPLETED {date}]->(Course)
- (Employee)-[:HAS_ROLE]->(Role)
- (Employee)-[:BELONGS_TO]->(Department)
- (Course)-[:TEACHES {level}]->(Skill)
- (Course)-[:REQUIRES]->(Course)          -- prerequisite
- (Role)-[:REQUIRES_SKILL]->(Skill)
- (Skill)-[:PREREQUISITE_FOR]->(Skill)
"""

CYPHER_SYSTEM = f"""You are a Neo4j Cypher expert for an L&D Knowledge Graph.
Generate a valid Cypher query to answer the user's question.

Graph schema:
{SCHEMA}

Rules:
- Return ONLY the Cypher query, no explanation.
- Use OPTIONAL MATCH for nullable paths.
- Always RETURN readable properties, not node objects.
- Limit to 20 results unless asked otherwise.
- Use case-insensitive matching with toLower() where helpful.
"""


class KnowledgeGraphRAG:
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str,
                 openai_api_key: str, model_name: str = "gpt-4o"):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.client = OpenAI(api_key=openai_api_key)
        self.model_name = model_name

    # ── Graph population ─────────────────────────────────────────
    def build_graph(self, file_path: str) -> dict:
        """Parse the text knowledge base and populate Neo4j."""
        self.clear_graph()
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        employees   = self._parse_employees(text)
        skills      = self._parse_skills(text)
        courses     = self._parse_courses(text)
        roles       = self._parse_roles(text)

        with self.driver.session() as s:
            # Constraints
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Employee) REQUIRE e.name IS UNIQUE")
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (s:Skill)    REQUIRE s.name IS UNIQUE")
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (c:Course)   REQUIRE c.title IS UNIQUE")
            s.run("CREATE CONSTRAINT IF NOT EXISTS FOR (r:Role)     REQUIRE r.title IS UNIQUE")

            for emp in employees:
                self._create_employee(s, emp)
            for sk in skills:
                self._create_skill(s, sk)
            for co in courses:
                self._create_course(s, co)
            for ro in roles:
                self._create_role(s, ro)

            # Relationships
            for emp in employees:
                self._link_employee(s, emp)
            for co in courses:
                self._link_course(s, co)
            for ro in roles:
                self._link_role(s, ro)

        stats = self.get_stats()
        return stats

    # ── Parsing helpers ──────────────────────────────────────────
    def _parse_employees(self, text):
        blocks, employees = text.split("=== SKILLS CATALOG ===")[0], []
        pattern = re.compile(
            r"Employee: (.+?)\nRole: (.+?)\nDepartment: (.+?)\n"
            r"Skills: (.+?)\nCompleted Courses: (.+?)\nMissing Skills: (.+?)\n"
            r"Years of Experience: (\d+)", re.DOTALL)
        for m in pattern.finditer(blocks):
            completed = []
            for c in m.group(5).split(","):
                c = c.strip()
                date_match = re.search(r"\((\d{4}-\d{2})\)", c)
                title = re.sub(r"\s*\(.*?\)", "", c).strip()
                completed.append({"title": title, "date": date_match.group(1) if date_match else ""})
            employees.append({
                "name": m.group(1).strip(),
                "role": m.group(2).strip(),
                "department": m.group(3).strip(),
                "skills": [s.strip() for s in m.group(4).split(",")],
                "completed": completed,
                "missing": [s.strip() for s in m.group(6).split(",")],
                "experience_years": int(m.group(7))
            })
        return employees

    def _parse_skills(self, text):
        section = text.split("=== SKILLS CATALOG ===")[1].split("=== COURSES CATALOG ===")[0]
        skills, pattern = [], re.compile(
            r"Skill: (.+?)\nDomain: (.+?)\nDescription: (.+?)\n"
            r"Required For Roles: (.+?)\nPrerequisite Skills: (.+?)\n", re.DOTALL)
        for m in pattern.finditer(section):
            skills.append({
                "name": m.group(1).strip(), "domain": m.group(2).strip(),
                "description": m.group(3).strip().replace("\n", " "),
                "required_for": [r.strip() for r in m.group(4).split(",")],
                "prereq_skills": [] if "None" in m.group(5)
                                 else [s.strip().split("(")[0].strip() for s in m.group(5).split(",")]
            })
        return skills

    def _parse_courses(self, text):
        section = text.split("=== COURSES CATALOG ===")[1].split("=== ROLES & REQUIREMENTS ===")[0]
        courses, pattern = [], re.compile(
            r"Course: (.+?)\nDuration: (.+?)\nMode: (.+?)\nProvider: (.+?)\n"
            r"Teaches Skills: (.+?)\nPrerequisite Courses: (.+?)\nCost: (.+?)\n", re.DOTALL)
        for m in pattern.finditer(section):
            cost_str = m.group(7).strip()
            cost = 0 if "Free" in cost_str else int(re.sub(r"[^\d]", "", cost_str))
            prereq_raw = m.group(6).strip()
            prereqs = [] if "None" in prereq_raw else [p.strip().split("(")[0].strip() for p in prereq_raw.split(",")]
            teaches_raw = m.group(5).strip()
            tm = re.match(r"(.+?)\s*\((.+?)\)", teaches_raw)
            teaches_skill = tm.group(1).strip() if tm else teaches_raw
            courses.append({
                "title": m.group(1).strip(), "duration": m.group(2).strip(),
                "mode": m.group(3).strip(), "provider": m.group(4).strip(),
                "teaches_skill": teaches_skill, "prereqs": prereqs, "cost_inr": cost
            })
        return courses

    def _parse_roles(self, text):
        section = text.split("=== ROLES & REQUIREMENTS ===")[1].split("=== TRAINING POLICIES ===")[0]
        roles, pattern = [], re.compile(
            r"Role: (.+?)\nLevel: (.+?)\nDepartment: (.+?)\n"
            r"Required Skills: (.+?)\nNice to Have: (.+?)\nCareer Progression: (.+?)\n", re.DOTALL)
        for m in pattern.finditer(section):
            roles.append({
                "title": m.group(1).strip(), "level": m.group(2).strip(),
                "department": m.group(3).strip(),
                "required_skills": [s.strip() for s in m.group(4).split(",")],
                "nice_to_have": [s.strip() for s in m.group(5).split(",")],
                "progression": m.group(6).strip()
            })
        return roles

    # ── Neo4j writers ────────────────────────────────────────────
    def _create_employee(self, s, emp):
        s.run("""MERGE (e:Employee {name: $name})
                 SET e.role=$role, e.department=$dept, e.experience_years=$exp""",
              name=emp["name"], role=emp["role"], dept=emp["department"], exp=emp["experience_years"])
        s.run("MERGE (d:Department {name: $dept})", dept=emp["department"])

    def _create_skill(self, s, sk):
        s.run("MERGE (s:Skill {name: $name}) SET s.domain=$domain, s.description=$desc",
              name=sk["name"], domain=sk["domain"], desc=sk["description"])

    def _create_course(self, s, co):
        s.run("MERGE (c:Course {title: $title}) SET c.mode=$mode, c.provider=$prov, c.cost_inr=$cost",
              title=co["title"], mode=co["mode"], prov=co["provider"], cost=co["cost_inr"])

    def _create_role(self, s, ro):
        s.run("MERGE (r:Role {title: $title}) SET r.level=$level, r.department=$dept",
              title=ro["title"], level=ro["level"], dept=ro["department"])

    def _link_employee(self, s, emp):
        s.run("MATCH (e:Employee {name:$n}) MATCH (d:Department {name:$d}) MERGE (e)-[:BELONGS_TO]->(d)",
              n=emp["name"], d=emp["department"])
        s.run("MATCH (e:Employee {name:$n}) MATCH (r:Role {title:$r}) MERGE (e)-[:HAS_ROLE]->(r)",
              n=emp["name"], r=emp["role"])
        for sk in emp["skills"]:
            s.run("MATCH (e:Employee {name:$n}) MERGE (s:Skill {name:$sk}) MERGE (e)-[:HAS_SKILL]->(s)",
                  n=emp["name"], sk=sk)
        for co in emp["completed"]:
            s.run("MATCH (e:Employee {name:$n}) MERGE (c:Course {title:$t}) MERGE (e)-[:COMPLETED {date:$d}]->(c)",
                  n=emp["name"], t=co["title"], d=co["date"])
        for ms in emp["missing"]:
            s.run("MATCH (e:Employee {name:$n}) MERGE (s:Skill {name:$sk}) MERGE (e)-[:MISSING_SKILL]->(s)",
                  n=emp["name"], sk=ms)

    def _link_course(self, s, co):
        s.run("MATCH (c:Course {title:$t}) MERGE (sk:Skill {name:$sk}) MERGE (c)-[:TEACHES]->(sk)",
              t=co["title"], sk=co["teaches_skill"])
        for pre in co["prereqs"]:
            s.run("MATCH (c:Course {title:$t}) MERGE (p:Course {title:$pre}) MERGE (c)-[:REQUIRES]->(p)",
                  t=co["title"], pre=pre)

    def _link_role(self, s, ro):
        for sk in ro["required_skills"]:
            s.run("MATCH (r:Role {title:$t}) MERGE (s:Skill {name:$sk}) MERGE (r)-[:REQUIRES_SKILL]->(s)",
                  t=ro["title"], sk=sk)

    # ── Query pipeline ───────────────────────────────────────────
    def generate_cypher(self, question: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": CYPHER_SYSTEM},
                {"role": "user",   "content": question}
            ],
            temperature=0.1, max_tokens=400
        )
        cypher = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        cypher = re.sub(r"```(?:cypher)?", "", cypher).replace("```", "").strip()
        return cypher

    def run_cypher(self, cypher: str) -> list:
        with self.driver.session() as s:
            result = s.run(cypher)
            return [dict(r) for r in result]

    def generate_answer(self, question: str, graph_results: list, cypher: str) -> str:
        context = f"Graph query used:\n{cypher}\n\nQuery results:\n"
        if graph_results:
            for i, row in enumerate(graph_results[:15], 1):
                context += f"{i}. {row}\n"
        else:
            context += "No results found."

        prompt = f"""You are an L&D assistant. Answer the question using the graph query results below.
Be specific — name employees, courses, skills when available.
If results are empty, explain what that means.

{context}

Question: {question}

Answer:"""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2, max_tokens=600
        )
        return response.choices[0].message.content.strip()

    def query(self, question: str) -> dict:
        t0 = time.time()
        cypher = self.generate_cypher(question)
        t1 = time.time()
        try:
            results = self.run_cypher(cypher)
            error = None
        except Exception as e:
            results = []
            error = str(e)
        t2 = time.time()
        answer = self.generate_answer(question, results, cypher)
        t3 = time.time()

        return {
            "answer": answer,
            "cypher_query": cypher,
            "graph_results": results,
            "cypher_gen_time": t1 - t0,
            "graph_query_time": t2 - t1,
            "generation_time": t3 - t2,
            "total_time": t3 - t0,
            "num_results": len(results),
            "error": error,
            "method": "Knowledge Graph RAG (Neo4j)"
        }

    # ── Utils ────────────────────────────────────────────────────
    def get_stats(self) -> dict:
        with self.driver.session() as s:
            nodes = s.run("MATCH (n) RETURN count(n) AS count").single()["count"]
            rels  = s.run("MATCH ()-[r]->() RETURN count(r) AS count").single()["count"]
            emps  = s.run("MATCH (e:Employee) RETURN count(e) AS count").single()["count"]
            skills= s.run("MATCH (s:Skill) RETURN count(s) AS count").single()["count"]
            courses=s.run("MATCH (c:Course) RETURN count(c) AS count").single()["count"]
        return {"nodes": nodes, "relationships": rels,
                "employees": emps, "skills": skills, "courses": courses}

    def clear_graph(self):
        with self.driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")

    def close(self):
        self.driver.close()


