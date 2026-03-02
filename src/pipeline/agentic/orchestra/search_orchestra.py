import re

from src.pipeline.agentic.orchestra_config import ResponseCache


class SearchOrchestra:
    @staticmethod
    def verifier_parser(response):
        verify_start = '<verify>'
        verify_terminal = '</verify>'
        pattern = re.compile(rf'{verify_start}.*{verify_terminal}')
        matches = re.findall(pattern, response)
        if len(matches) > 0 and matches[-1][len(verify_start):-1*len(verify_terminal)] == "yes":
            condition = "yes"
        else:
            condition = "no"
        return ResponseCache(condition=condition)
        
    def search_answer_parser(response):
        search_answer_start = '<answer>'
        search_answer_terminal = '</answer>'
        pattern = re.compile(rf'{search_answer_start}.*{search_answer_terminal}')
        matches = re.findall(pattern, response)
        if len(matches) > 0:
            team_context = matches[-1][len(search_answer_start):-1*len(search_answer_terminal)]
        else:
            team_context = ""
        return ResponseCache(team_context=team_context)