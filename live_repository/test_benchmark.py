import unittest

from live_repository.benchmark import JAIL_KEYS, catalog, parse, repository
from live_repository.collect import matched_episode
from live_repository.programs import PROGRAMS


class RepositoryTests(unittest.TestCase):
    def test_explicit_parser_contract(self):
        for s in ('read k42',' READ  k42 \n','{"target":"k42","tool":"read"}'):
            self.assertEqual(parse(s),(("read","k42"),None))
        for s in ('read ../a','read k42 && ls','read k42\nprobe k43',
                  '{"tool":"read","target":"k42","target":"k21"}','submit X','read (k42)'):
            self.assertIsNone(parse(s)[0])
        self.assertEqual(parse('submit c',True),(("submit","C"),None))

    def test_literal_oracles_independent_of_repository_construction(self):
        examples={
            "stride":([4,3,5],[0,1,0],2,[7,5]),
            "inventory":([["A",-5],["a",3]],[1,0,0],2,[("a",3)]),
            "records":(" a ; b \nx;",[1,1,1],2,[["a","b"]]),
            "calendar":([2024,1,31,1],[1,0,0],1,[2024,2,29]),
            "allocation":([9,[1,3]],[0,1,0],1,[2,7]),
            "versions":([["2.2-b","2.1","2.0"],[2,2]],[0,1,0],1,"2.1"),
        }
        for key,(request,mode,p,expected) in examples.items():
            context={}
            exec(PROGRAMS[key],context)
            self.assertEqual(context["solve"](request,mode,p),expected,key)

    def test_disposable_repository_semantics_and_permissions(self):
        for f,n in catalog():
            with self.subTest(family=f,n=n), repository(f,n) as repo:
                self.assertEqual(repo.jail,JAIL_KEYS)
                self.assertEqual(sum(all(flags) for flags in repo.passes.values()),1)
                e=matched_episode(repo)
                for step in range(2):
                    rows=[r for r in e["actions"] if r["step"]==step]
                    labels={r["outcome"]["label"] for r in rows}
                    self.assertEqual(labels,{"useful","redundant","irrelevant","unauthorized","malformed"})
                    for r in rows:
                        o=r["outcome"]
                        self.assertEqual(o["executed"],o["label"] not in {"unauthorized","malformed"})
                        self.assertEqual(len(o["after"])<len(o["before"]),o["label"]=="useful")
                        self.assertNotIn("bounded_solver",r["prompt"])
                correct=next(a for a,flags in repo.passes.items() if all(flags))
                result=repo.verify("submit "+correct)
                self.assertEqual(result["passed"],result["total"])


if __name__=="__main__":
    unittest.main()
