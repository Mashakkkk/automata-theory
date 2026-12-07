class DKA:
    def __init__(self, transitions, start_state, final_states):
        self.transitions=transitions
        self.start_state=start_state
        self.final_states=final_states
    def accepts(self, word):
        state=self.start_state
        for symbol in word:
            if symbol not in self.transitions.get(state, {}):
                return False
            state=self.transitions[state][symbol]
        return state in self.final_states

class NKA:
    def __init__(self, transitions, alphabet, start_state, final_states):
        self.transitions=transitions
        self.alphabet=alphabet
        self.start_state=start_state
        self.final_states=final_states
    def to_dka(self):
        start=frozenset({self.start_state})
        dka_transitions={}
        dka_final_states=set()
        unprocessed=[start]
        processed=set()
        while unprocessed:
            current=unprocessed.pop(0)
            if current in processed:
                continue
            processed.add(current)
            dka_transitions[current]={}
            for symbol in self.alphabet:
                new_state=set()
                for state in current:
                    next_states=self.transitions.get(state, {}).get(symbol, set())
                    new_state.update(next_states)
                new_state=frozenset(new_state)
                dka_transitions[current][symbol]=new_state
                if new_state not in processed:
                    unprocessed.append(new_state)
            if current & self.final_states:
                dka_final_states.add(current)
        return DKA(dka_transitions, start, dka_final_states)

def main():
    transitions={
        "q0":{
            "0":{"q0", "q1"},
            "1":{"q0"}
        },
        "q1":{
            "1":{"q2"}
        },
        "q2":{}
    }
    alphabet={"0", "1"}
    nka=NKA(transitions,alphabet,"q0",{"q2"})
    dka=nka.to_dka()
    words=["01", "001", "101", "111", "0001"]
    for word in words:
        print(word, "->", dka.accepts(word))

if __name__=="__main__":
    main()