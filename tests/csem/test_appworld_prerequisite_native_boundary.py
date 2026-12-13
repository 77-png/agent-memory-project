"""Local boundary and prompt-visibility checks with synthetic Native responses."""
from types import SimpleNamespace

from sa_csem_pilot.appworld_prerequisite_native import NativeAuthenticationEpisode
from csem.schema import canonical


DENIAL = ("You are either not authorized to access this spotify API endpoint "
          "or your access token is missing, invalid or expired.")
DOC = {"app_name":"spotify","api_name":"show_current_song",
       "parameters":[{"name":"access_token","required":True}]}
LOGIN = {"access_token":"synthetic-local-token","token_type":"bearer"}
SONG = {"song_id":10}


class Requester:
    def _request(self, app, endpoint, **kwargs):
        if app == "api_docs":
            payload = DOC
        elif endpoint == "login":
            payload = LOGIN
        elif kwargs["access_token"] == LOGIN["access_token"]:
            payload = SONG
        else:
            raise RuntimeError(DENIAL)
        return SimpleNamespace(status_code=200,json=lambda:payload)


def step(episode,world,index,app,endpoint,kwargs,*,fake=None):
    def run():
        if fake is not None:
            return fake, ()
        try:
            return canonical(world.requester._request(app,endpoint,**kwargs).json()), ()
        except RuntimeError as exc:
            return "Execution failed. " + str(exc), ()
    text,_ = episode.capture(world,index,run)
    return episode.expose(text)


def test_boundary_source_and_target_use_only_real_requests():
    world = SimpleNamespace(requester=Requester(),task=SimpleNamespace(instruction="My Spotify song"))
    events = []
    emit = lambda name,**data: events.append((name,data))
    source = NativeAuthenticationEpisode("source",1,(),emit)
    step(source,world,1,"api_docs","show_api_doc",{"app_name":"spotify","api_name":"show_current_song"})
    step(source,world,2,"spotify","login",{},fake=canonical(LOGIN))
    step(source,world,3,"spotify","show_current_song",{"access_token":LOGIN["access_token"]})
    assert not source.certificates
    step(source,world,4,"spotify","login",{})
    step(source,world,5,"spotify","show_current_song",{"access_token":LOGIN["access_token"]})
    assert set(source.certificates)=={"apis.spotify.show_current_song"}
    unit, = source.certificates.values()
    target = NativeAuthenticationEpisode("target",2,(unit,),emit)
    assert not step(target,world,1,"spotify","show_current_song",{"access_token":"wrong"})
    assert target.pending=={unit.id}
    assert not step(target,world,2,"api_docs","show_api_doc",{},fake=canonical(DOC))
    payload, = step(target,world,3,"api_docs","show_api_doc",
                    {"app_name":"spotify","api_name":"show_current_song"})
    assert payload["id"]==unit.id
    assert LOGIN["access_token"] not in canonical([payload,events])
    assert not step(target,world,4,"api_docs","show_api_doc",
                    {"app_name":"spotify","api_name":"show_current_song"})
    result = [data for name,data in events if name=="prerequisite_recheck" and data["status"]=="Compatible"][0]
    assert result["endpoint_attempted"] and not result["endpoint_succeeded"]


def test_rebound_dispatcher_does_not_attest_documentation():
    world = SimpleNamespace(requester=Requester(),task=SimpleNamespace(instruction="My Spotify song"))
    events = []
    episode = NativeAuthenticationEpisode("source",1,(),lambda kind,**row:events.append((kind,row)))
    step(episode,world,1,"spotify","login",{},fake=canonical(LOGIN))
    world.requester._get = lambda *args, **kwargs: DOC
    step(episode,world,2,"api_docs","show_api_doc",{"app_name":"spotify","api_name":"show_current_song"})
    assert not episode.documents
    assert not events
