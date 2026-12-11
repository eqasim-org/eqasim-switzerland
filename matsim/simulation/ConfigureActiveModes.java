import org.eqasim.switzerland.ch_cmdp.routing.ActiveModeRouting;
import org.eqasim.switzerland.ch_cmdp.routing.bike.BikeConfigGroup;
import org.eqasim.switzerland.ch_cmdp.routing.walk.WalkConfigGroup;
import org.matsim.core.config.ConfigUtils;
import org.matsim.core.config.ConfigWriter;

class ConfigureActiveModes {
    public static void main(String[] args) {
        var config = ConfigUtils.loadConfig(args[0], new WalkConfigGroup(), new BikeConfigGroup());
        ActiveModeRouting.prepareConfig(config);
        new ConfigWriter(config).write(args[0]);
    }
}
