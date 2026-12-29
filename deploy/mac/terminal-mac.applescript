-- Iconita "Terminal Mac": porneste aplicatia la clic, o opreste la Quit. Logica e in app-mac.sh (copiat in Resources).
-- Text doar ASCII aici; mesajele cu diacritice vin din app-mac.sh.
on ctl(verb_)
	return do shell script "/bin/bash " & quoted form of (POSIX path of (path to me) & "Contents/Resources/app-mac.sh") & " " & verb_
end ctl

on showTerminal()
	set maxWait to 180
	try
		ctl("start")
		set progress total steps to -1
		set progress description to "Terminal Mac porneste..."
		set waited to 0
		repeat until ctl("ready") is "ready"
			if waited is greater than or equal to maxWait then error "Terminal Mac nu a raspuns in " & maxWait & " de secunde."
			delay 1
			set waited to waited + 1
		end repeat
		set progress total steps to 0
		set progress description to ""
		ctl("open")
	on error msg number n
		if n is not -128 then
			activate
			display dialog msg with title "Terminal Mac" buttons {"OK"} default button 1 with icon stop
		end if
		tell me to quit
	end try
end showTerminal

on run
	showTerminal()
end run

on reopen
	showTerminal()
end reopen

on quit
	try
		ctl("stop")
	end try
	continue quit
end quit
