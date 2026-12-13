"""Lazy Native ScienceWorld owner; importing performs no JVM or file I/O."""
class NativeScienceWorldOwner:
    def __init__(self,task_id,max_steps=64):
        from scienceworld import ScienceWorldEnv
        name,variation=task_id.rsplit(":",1)
        self.env=ScienceWorldEnv("",envStepLimit=max_steps)
        self.env.load(name,int(variation),"",generateGoldPath=False)
        # ScienceWorld 1.2.3's binding supplies a variation but exposes no
        # native random-seed argument in this path. Do not call it seed 0.
        self.native_seed_applied = False
    def reset(self):return self.env.reset()
    def taskdescription(self):return self.env.taskdescription()
    def step(self,action):return self.env.step(action)
    def get_valid_action_object_combinations(self):return self.env.get_valid_action_object_combinations()
    def close(self):return self.env.close()

class NativeScienceWorldFactory:
    def __init__(self,max_steps):self.max_steps=max_steps;self.owners=[]
    def __call__(self,task_id,*_):
        owner=NativeScienceWorldOwner(task_id,self.max_steps);self.owners.append(owner);return owner
